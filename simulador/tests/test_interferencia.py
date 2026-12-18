"""Pruebas del modelo de interferencia y captura.

Los valores esperados están calculados a mano; cada prueba deja la cuenta en
un comentario. Los instantes son fracciones binarias exactas (0.25, 0.5, ...)
para que los casos de borde no dependan del redondeo.
"""

import math
import unittest

import numpy as np

from lorasim import interferencia
from lorasim.interferencia import ModeloInterferencia, PaqueteEnAire, evaluar


def paquete(pr_dbm, sf=7, t=0.0, t_aire=1.0, canal=0):
    return PaqueteEnAire(t_inicio_s=t, t_aire_s=t_aire, canal=canal, sf=sf, pr_dbm=pr_dbm)


def recibidos(paquetes, **opciones):
    return [r.recibido for r in evaluar(paquetes, ModeloInterferencia(**opciones))]


class PotenciasTest(unittest.TestCase):
    def test_suma_de_potencias(self):
        # Dos señales iguales suman 3.0103 dB: -110 dBm + -110 dBm = -106.9897 dBm.
        self.assertAlmostEqual(interferencia.suma_potencias_dbm([-110, -110]), -106.9897, places=4)
        self.assertEqual(interferencia.suma_potencias_dbm([-110]), -110)
        self.assertEqual(interferencia.suma_potencias_dbm([]), -math.inf)

    def test_sinr_con_dos_interferentes(self):
        # p = 1e-10 mW; interferentes 2 x 1e-11 mW -> 1e-10 / 2e-11 = 5 -> 6.9897 dB.
        self.assertAlmostEqual(interferencia.sinr_db(-100, [-110, -110]), 6.9897, places=4)

    def test_sinr_con_ruido(self):
        # 1e-10 / (1e-11 + 2 x 1e-11) = 3.333 -> 5.2288 dB.
        self.assertAlmostEqual(interferencia.sinr_db(-100, [-110, -110], ruido_dbm=-110), 5.2288, places=4)

    def test_sinr_sin_interferentes(self):
        # Sin interferentes queda la SNR: -100 - (-117) = 17 dB.
        self.assertEqual(interferencia.sinr_db(-100, [], ruido_dbm=-117), 17)
        self.assertEqual(interferencia.sinr_db(-100, []), math.inf)


class TablaCroceTest(unittest.TestCase):
    def test_tabla_I_simulacion(self):
        tabla = interferencia.cargar_umbrales_croce("simulacion")
        self.assertEqual(len(tabla), 49)  # SF6..SF12 x SF6..SF12
        self.assertEqual(tabla[(7, 8)], -11)
        self.assertEqual(tabla[(8, 7)], -13)  # no es simétrica
        self.assertEqual(tabla[(6, 7)], -8)
        self.assertEqual(tabla[(12, 7)], -24)
        self.assertTrue(all(tabla[(sf, sf)] == 0 for sf in range(6, 13)))

    def test_tabla_II_sx1272(self):
        tabla = interferencia.cargar_umbrales_croce("sx1272")
        self.assertEqual(len(tabla), 36)  # SF7..SF12 x SF7..SF12
        self.assertEqual(tabla[(7, 8)], -8)
        self.assertEqual(tabla[(12, 7)], -25)
        self.assertTrue(all(tabla[(sf, sf)] == 1 for sf in range(7, 13)))
        self.assertNotIn((6, 7), tabla)

    def test_tabla_desconocida(self):
        with self.assertRaises(ValueError):
            interferencia.cargar_umbrales_croce("goursaud")

    def test_umbral_segun_nivel(self):
        self.assertEqual(ModeloInterferencia(nivel=1).umbral_sir_db(7, 7), math.inf)
        self.assertEqual(ModeloInterferencia(nivel=1).umbral_sir_db(7, 9), -math.inf)
        self.assertEqual(ModeloInterferencia(nivel=2).umbral_sir_db(7, 7), 6.0)
        self.assertEqual(ModeloInterferencia(nivel=2).umbral_sir_db(7, 9), -math.inf)
        self.assertEqual(ModeloInterferencia(nivel=3).umbral_sir_db(7, 7), 6.0)
        self.assertEqual(ModeloInterferencia(nivel=3).umbral_sir_db(7, 9), -13)
        self.assertEqual(ModeloInterferencia(nivel=3, tabla="sx1272").umbral_sir_db(7, 9), -9)
        self.assertEqual(ModeloInterferencia(nivel=3, gamma_cap_db=None).umbral_sir_db(7, 7), 0)
        self.assertEqual(ModeloInterferencia(nivel=2, gamma_cap_db=None, tabla="sx1272").umbral_sir_db(7, 7), 1)


class SuperposicionTest(unittest.TestCase):
    def test_se_superponen(self):
        a = paquete(-100, t=0.0, t_aire=0.5)
        self.assertTrue(interferencia.se_superponen(a, paquete(-100, t=0.25, t_aire=0.5)))
        self.assertTrue(interferencia.se_superponen(a, paquete(-100, t=0.125, t_aire=0.25)))  # contenido
        self.assertFalse(interferencia.se_superponen(a, paquete(-100, t=0.75, t_aire=0.5)))
        self.assertFalse(interferencia.se_superponen(a, paquete(-100, t=0.25, t_aire=0.5, canal=1)))

    def test_paquetes_contiguos_no_interfieren(self):
        # El segundo empieza en el instante exacto en que termina el primero.
        a = paquete(-100, t=0.0, t_aire=0.5)
        b = paquete(-100, t=0.5, t_aire=0.5)
        self.assertFalse(interferencia.se_superponen(a, b))
        self.assertEqual(recibidos([a, b], nivel=1), [True, True])

    def test_interferentes_en_orden_de_entrada(self):
        # Cadena A-B-C: B se superpone con A y con C, que no se tocan entre sí.
        # Se pasan desordenados para comprobar que el resultado respeta la entrada.
        c = paquete(-100, t=1.5)
        a = paquete(-100, t=0.0)
        b = paquete(-100, t=0.75)
        r = evaluar([c, a, b], ModeloInterferencia(nivel=1))
        self.assertEqual([x.interferentes for x in r], [(2,), (2,), (0, 1)])
        self.assertEqual([x.recibido for x in r], [False, False, False])


class Nivel1Test(unittest.TestCase):
    def test_colision_co_sf_destruye_ambos(self):
        # Sin captura: 40 dB de diferencia no salvan al paquete fuerte.
        r = evaluar([paquete(-80), paquete(-120, t=0.5)], ModeloInterferencia(nivel=1))
        self.assertEqual([x.recibido for x in r], [False, False])
        self.assertEqual([x.causa for x in r], ["co_sf", "co_sf"])
        self.assertEqual(r[0].sir_db, {7: 40})

    def test_sf_distintos_son_ortogonales(self):
        r = evaluar([paquete(-120, sf=7), paquete(-60, sf=9)], ModeloInterferencia(nivel=1))
        self.assertEqual([x.recibido for x in r], [True, True])
        self.assertEqual([x.causa for x in r], [None, None])

    def test_canales_distintos_no_interfieren(self):
        r = evaluar([paquete(-100, canal=0), paquete(-100, canal=1)], ModeloInterferencia(nivel=1))
        self.assertEqual([x.recibido for x in r], [True, True])
        self.assertEqual(r[0].interferentes, ())

    def test_sin_superposicion_temporal(self):
        self.assertEqual(recibidos([paquete(-100, t=0.0), paquete(-100, t=1.25)], nivel=1), [True, True])

    def test_aloha_puro(self):
        # Verificación analítica de la memoria: P_s = exp(-2G) con llegadas de
        # Poisson, un canal, un SF y sin captura. G = lambda T_air = 0.25.
        rng = np.random.default_rng(2026)
        n, t_aire, carga = 20_000, 0.1, 0.25
        inicios = rng.uniform(0, n * t_aire / carga, n)
        paquetes = [paquete(-100, t=float(t), t_aire=t_aire) for t in inicios]
        exito = np.mean(recibidos(paquetes, nivel=1))
        self.assertAlmostEqual(exito, math.exp(-2 * carga), delta=0.015)  # 0.6065


class Nivel2Test(unittest.TestCase):
    def test_captura_en_el_umbral(self):
        # SIR del fuerte: -100 - (-106) = 6 dB >= 6 dB -> se recibe.
        # SIR del débil: -6 dB -> se pierde.
        r = evaluar([paquete(-100), paquete(-106, t=0.5)], ModeloInterferencia(nivel=2))
        self.assertEqual([x.recibido for x in r], [True, False])
        self.assertEqual([x.causa for x in r], [None, "co_sf"])
        self.assertEqual(r[0].sir_db, {7: 6})
        self.assertEqual(r[1].sir_db, {7: -6})

    def test_captura_por_debajo_del_umbral(self):
        # SIR = 5.9 dB < 6 dB: se pierden los dos.
        self.assertEqual(recibidos([paquete(-100), paquete(-105.9)], nivel=2), [False, False])

    def test_gamma_cap_parametrizable(self):
        # Análisis de sensibilidad con gamma_cap = 0 dB: alcanza con 0.5 dB.
        par = [paquete(-100), paquete(-100.5)]
        self.assertEqual(recibidos(par, nivel=2, gamma_cap_db=0.0), [True, False])
        self.assertEqual(recibidos(par, nivel=2, gamma_cap_db=6.0), [False, False])
        # gamma_cap = None toma la diagonal de la tabla: 0 dB (I) o 1 dB (II).
        self.assertEqual(recibidos(par, nivel=2, gamma_cap_db=None), [True, False])
        self.assertEqual(recibidos(par, nivel=2, gamma_cap_db=None, tabla="sx1272"), [False, False])

    def test_inter_sf_se_ignora(self):
        # 60 dB por debajo de un interferente de otro SF: en el nivel 2 no importa.
        self.assertEqual(recibidos([paquete(-120, sf=7), paquete(-60, sf=9)], nivel=2), [True, True])

    def test_dos_interferentes_simultaneos_se_suman(self):
        # Cada interferente queda 7 dB abajo (captura por separado), pero juntos
        # suman -107 + 3.0103 = -103.9897 dBm -> SIR = 3.9897 dB < 6 dB.
        trio = [paquete(-100), paquete(-107), paquete(-107)]
        r = evaluar(trio, ModeloInterferencia(nivel=2))
        self.assertFalse(r[0].recibido)
        self.assertAlmostEqual(r[0].sir_db[7], 3.9897, places=4)
        # Con evaluación por pares decide el más fuerte: SIR = 7 dB.
        r = evaluar(trio, ModeloInterferencia(nivel=2, combinacion="par"))
        self.assertTrue(r[0].recibido)
        self.assertEqual(r[0].sir_db, {7: 7})

    def test_interferentes_no_simultaneos_no_se_suman(self):
        # B ocupa [0, 0.25] y C ocupa [0.5, 0.75]: nunca coinciden, así que la
        # interferencia sobre A es de -107 dBm en todo instante -> SIR = 7 dB.
        a = paquete(-100, t=0.0, t_aire=1.0)
        b = paquete(-107, t=0.0, t_aire=0.25)
        c = paquete(-107, t=0.5, t_aire=0.25)
        r = evaluar([a, b, c], ModeloInterferencia(nivel=2))
        self.assertEqual(r[0].interferentes, (1, 2))
        self.assertEqual(r[0].sir_db, {7: 7})
        self.assertEqual([x.recibido for x in r], [True, False, False])

    def test_solapamiento_parcial_de_interferentes(self):
        # B [0, 0.5] y C [0.25, 0.75] coinciden en [0.25, 0.5]: ahí suman
        # -103.9897 dBm y A pierde la captura aunque el resto del tiempo la tenga.
        a = paquete(-100, t=0.0, t_aire=1.0)
        b = paquete(-107, t=0.0, t_aire=0.5)
        c = paquete(-107, t=0.25, t_aire=0.5)
        r = evaluar([a, b, c], ModeloInterferencia(nivel=2))
        self.assertFalse(r[0].recibido)
        self.assertAlmostEqual(r[0].sir_db[7], 3.9897, places=4)


class Nivel3Test(unittest.TestCase):
    def test_umbral_inter_sf_tabla_I(self):
        # SF7 frente a SF9: umbral -13 dB (Tabla I). SIR = -110 - (-97) = -13 dB -> se recibe.
        # El SF9 tiene SIR = +13 dB frente a un umbral de -17 dB.
        r = evaluar([paquete(-110, sf=7), paquete(-97, sf=9)], ModeloInterferencia(nivel=3))
        self.assertEqual([x.recibido for x in r], [True, True])
        self.assertEqual(r[0].sir_db, {9: -13})
        # Con 0.1 dB más de interferente, SIR = -13.1 dB < -13 dB.
        r = evaluar([paquete(-110, sf=7), paquete(-96.9, sf=9)], ModeloInterferencia(nivel=3))
        self.assertEqual([x.recibido for x in r], [False, True])
        self.assertEqual(r[0].causa, "inter_sf")

    def test_tabla_II_es_mas_exigente(self):
        # Mismo caso con la Tabla II (SX1272): el umbral SF7/SF9 es -9 dB.
        par = [paquete(-110, sf=7), paquete(-97, sf=9)]
        self.assertEqual(recibidos(par, nivel=3, tabla="sx1272"), [False, True])
        # En el nivel 2 el mismo par se recibe completo (SF ortogonales).
        self.assertEqual(recibidos(par, nivel=2), [True, True])

    def test_matriz_no_simetrica(self):
        # SF12 soporta a un SF7 24 dB más fuerte (umbral -24 dB)...
        self.assertEqual(recibidos([paquete(-120, sf=12), paquete(-96, sf=7)], nivel=3), [True, True])
        # ...pero SF7 sólo soporta a un SF12 14 dB más fuerte (umbral -14 dB).
        self.assertEqual(recibidos([paquete(-120, sf=7), paquete(-106, sf=12)], nivel=3), [True, True])
        self.assertEqual(recibidos([paquete(-120, sf=7), paquete(-105.9, sf=12)], nivel=3), [False, True])

    def test_co_sf_usa_gamma_cap(self):
        # En el nivel 3 la captura co-SF sigue usando gamma_cap, no la diagonal.
        par = [paquete(-100), paquete(-103)]
        self.assertEqual(recibidos(par, nivel=3), [False, False])
        self.assertEqual(recibidos(par, nivel=3, gamma_cap_db=None), [True, False])

    def test_co_sf_e_inter_sf_a_la_vez(self):
        # A (SF7, -100 dBm) captura frente a B (SF7, -107 dBm): SIR = 7 dB.
        # Pero C (SF8, -88 dBm) deja SIR = -12 dB < -11 dB.
        r = evaluar([paquete(-100, sf=7), paquete(-107, sf=7), paquete(-88, sf=8)], ModeloInterferencia(nivel=3))
        self.assertEqual(r[0].sir_db, {7: 7, 8: -12})
        self.assertEqual([x.recibido for x in r], [False, False, True])
        self.assertEqual([x.causa for x in r], ["inter_sf", "co_sf", None])

    def test_interferentes_del_mismo_sf_se_suman(self):
        # Dos SF8 de -101 dBm suman -97.9897 dBm -> SIR = -12.0103 dB < -11 dB.
        trio = [paquete(-110, sf=7), paquete(-101, sf=8), paquete(-101, sf=8)]
        r = evaluar(trio, ModeloInterferencia(nivel=3))
        self.assertFalse(r[0].recibido)
        self.assertAlmostEqual(r[0].sir_db[8], -12.0103, places=4)
        # Por pares, cada uno deja SIR = -9 dB >= -11 dB.
        self.assertTrue(evaluar(trio, ModeloInterferencia(nivel=3, combinacion="par"))[0].recibido)

    def test_interferentes_de_sf_distintos_no_se_suman(self):
        # SF8 a -100 dBm: SIR = -10 dB >= -11 dB. SF9 a -98 dBm: SIR = -12 dB >= -13 dB.
        # Cada SF interferente se compara con su propio umbral.
        r = evaluar([paquete(-110, sf=7), paquete(-100, sf=8), paquete(-98, sf=9)], ModeloInterferencia(nivel=3))
        self.assertTrue(r[0].recibido)
        self.assertEqual(r[0].sir_db, {8: -10, 9: -12})

    def test_sf6_no_esta_en_la_tabla_II(self):
        par = [paquete(-100, sf=6), paquete(-100, sf=7)]
        self.assertEqual(recibidos(par, nivel=3), [True, True])  # Tabla I: umbrales -8 y -11 dB
        with self.assertRaises(ValueError):
            evaluar(par, ModeloInterferencia(nivel=3, tabla="sx1272"))


class SinrTest(unittest.TestCase):
    def test_sinr_informada(self):
        # A: 1e-10 mW; B y C: 1e-11 mW cada uno; ruido: 1e-11 mW.
        # Sin ruido: 1e-10 / 2e-11 = 5 -> 6.9897 dB. Con ruido: 1e-10 / 3e-11 -> 5.2288 dB.
        trio = [paquete(-100, sf=7), paquete(-110, sf=8), paquete(-110, sf=9)]
        self.assertAlmostEqual(evaluar(trio)[0].sinr_db, 6.9897, places=4)
        self.assertAlmostEqual(evaluar(trio, ModeloInterferencia(ruido_dbm=-110))[0].sinr_db, 5.2288, places=4)

    def test_sinr_sin_interferentes(self):
        self.assertEqual(evaluar([paquete(-100)])[0].sinr_db, math.inf)
        self.assertEqual(evaluar([paquete(-100)], ModeloInterferencia(ruido_dbm=-117))[0].sinr_db, 17)

    def test_sinr_usa_el_peor_instante(self):
        # B y C no coinciden en el tiempo: la SINR se calcula con uno solo, 10 dB.
        a = paquete(-100, sf=7, t=0.0, t_aire=1.0)
        b = paquete(-110, sf=8, t=0.0, t_aire=0.25)
        c = paquete(-110, sf=9, t=0.5, t_aire=0.25)
        self.assertEqual(evaluar([a, b, c])[0].sinr_db, 10)

    def test_sinr_no_decide_la_recepcion(self):
        # A (SF7, -110 dBm) frente a B (SF8, -100 dBm) y ruido de -117 dBm.
        # Inter-SF: SIR = -10 dB >= -11 dB -> se recibe.
        # SINR: 1e-11 / (1e-10 + 1.9953e-12) = 0.098044 -> -10.0858 dB. Queda por
        # debajo de SNR_req(SF7) = -7.5 dB, pero la SINR es sólo una métrica.
        par = [paquete(-110, sf=7), paquete(-100, sf=8)]
        r = evaluar(par, ModeloInterferencia(nivel=3, ruido_dbm=-117))
        self.assertEqual([x.recibido for x in r], [True, True])
        self.assertAlmostEqual(r[0].sinr_db, -10.0858, places=4)


class ValidacionTest(unittest.TestCase):
    def test_opciones_invalidas(self):
        for opciones in ({"nivel": 4}, {"tabla": "goursaud"}, {"combinacion": "energia"}):
            with self.assertRaises(ValueError):
                ModeloInterferencia(**opciones)

    def test_paquete_invalido(self):
        with self.assertRaises(ValueError):
            evaluar([paquete(-100, t_aire=0.0)])
        with self.assertRaises(ValueError):
            evaluar([paquete(-math.inf)])

    def test_lista_vacia(self):
        self.assertEqual(evaluar([]), [])

    def test_acepta_cualquier_objeto_con_los_atributos(self):
        class Tx:
            def __init__(self, t, pr):
                self.t_inicio_s, self.t_aire_s, self.canal, self.sf, self.pr_dbm = t, 1.0, "ch3", 7, pr

        self.assertEqual(recibidos([Tx(0.0, -100), Tx(0.5, -110)], nivel=2), [True, False])


def _tabla_croce_referencia(fuente):
    """Lee el CSV sin usar el módulo: {(sf_ref, sf_int): umbral}."""
    tabla = {}
    with open(interferencia.RUTA_CROCE, encoding="utf-8") as f:
        for linea in f:
            celdas = linea.strip().split(",")
            if celdas[0] != fuente:
                continue
            for sf_int, valor in zip(range(6, 13), celdas[2:]):
                if valor != "":
                    tabla[(int(celdas[1]), sf_int)] = float(valor)
    return tabla


def _referencia(paquetes, nivel, gamma_cap_db, tabla, combinacion):
    """Implementación de referencia por fuerza bruta: [(recibido, {SF: SIR})].

    No comparte código con el módulo: busca las superposiciones comparando
    todos los pares y obtiene la interferencia pico evaluando la suma en el
    punto medio de cada tramo entre instantes de cambio.
    """
    umbrales = _tabla_croce_referencia(tabla)
    salida = []
    for i, p in enumerate(paquetes):
        ini, fin = p.t_inicio_s, p.t_inicio_s + p.t_aire_s
        otros = [
            q
            for j, q in enumerate(paquetes)
            if j != i and q.canal == p.canal and q.t_inicio_s < fin and q.t_inicio_s + q.t_aire_s > ini
        ]
        cortes = {ini, fin}
        for q in otros:
            cortes.add(min(max(q.t_inicio_s, ini), fin))
            cortes.add(min(max(q.t_inicio_s + q.t_aire_s, ini), fin))
        cortes = sorted(cortes)
        medios = [(a + b) / 2 for a, b in zip(cortes, cortes[1:])]
        recibido = True
        sir = {}
        for sf in {q.sf for q in otros}:
            grupo = [q for q in otros if q.sf == sf]
            if combinacion == "par":
                pico_mw = max(10 ** (q.pr_dbm / 10) for q in grupo)
            else:
                pico_mw = max(
                    sum(10 ** (q.pr_dbm / 10) for q in grupo if q.t_inicio_s <= t < q.t_inicio_s + q.t_aire_s)
                    for t in medios
                )
            sir[sf] = p.pr_dbm - 10 * math.log10(pico_mw)
            if sf == p.sf:
                if nivel == 1:
                    recibido = False
                else:
                    umbral = gamma_cap_db if gamma_cap_db is not None else umbrales[(p.sf, sf)]
                    recibido = recibido and sir[sf] >= umbral
            elif nivel == 3:
                recibido = recibido and sir[sf] >= umbrales[(p.sf, sf)]
        salida.append((recibido, sir))
    return salida


class CruceConReferenciaTest(unittest.TestCase):
    """Escenarios aleatorios con semilla fija. Las potencias son continuas, así
    que ningún caso cae en un umbral y el redondeo no decide."""

    @staticmethod
    def _escenarios(cantidad, semilla):
        rng = np.random.default_rng(semilla)
        for _ in range(cantidad):
            duracion = float(rng.uniform(0.5, 20))
            yield rng, [
                PaqueteEnAire(
                    t_inicio_s=float(rng.uniform(0, duracion)),
                    t_aire_s=float(rng.uniform(0.02, 1.5)),
                    canal=int(rng.integers(0, 3)),
                    sf=int(rng.integers(7, 13)),
                    pr_dbm=float(rng.uniform(-130, -80)),
                )
                for _ in range(int(rng.integers(2, 40)))
            ]

    def test_coincide_con_fuerza_bruta(self):
        comparados = 0
        for _, paquetes in self._escenarios(25, semilla=12345):
            for nivel in (1, 2, 3):
                for gamma_cap_db in (6.0, 0.0, None):
                    for tabla in interferencia.TABLAS_CROCE:
                        for combinacion in interferencia.COMBINACIONES:
                            opciones = dict(nivel=nivel, gamma_cap_db=gamma_cap_db, tabla=tabla, combinacion=combinacion)
                            obtenido = evaluar(paquetes, ModeloInterferencia(**opciones))
                            esperado = _referencia(paquetes, **opciones)
                            for r, (recibido, sir) in zip(obtenido, esperado):
                                self.assertEqual(r.recibido, recibido, opciones)
                                self.assertEqual(r.sir_db.keys(), sir.keys(), opciones)
                                for sf in sir:
                                    self.assertAlmostEqual(r.sir_db[sf], sir[sf], places=6, msg=opciones)
                                comparados += 1
        self.assertGreater(comparados, 10_000)

    def test_propiedades(self):
        def rx(paquetes, **opciones):
            return np.array(recibidos(paquetes, **opciones))

        for rng, paquetes in self._escenarios(50, semilla=678):
            n1, n2, n3 = (rx(paquetes, nivel=nivel) for nivel in (1, 2, 3))
            # La captura sólo puede salvar paquetes; el nivel 3 sólo agrega causas de pérdida.
            self.assertTrue((n1 <= n2).all())
            self.assertTrue((n3 <= n2).all())
            # Bajar gamma_cap no pierde paquetes; sumar es más exigente que evaluar por pares.
            self.assertTrue((n3 <= rx(paquetes, nivel=3, gamma_cap_db=0.0)).all())
            self.assertTrue((n3 <= rx(paquetes, nivel=3, combinacion="par")).all())
            # El resultado no depende del orden de la lista ni del origen de tiempos
            # (el corrimiento es una potencia de 2 para no alterar los instantes).
            orden = rng.permutation(len(paquetes))
            movidos = [
                PaqueteEnAire(p.t_inicio_s + 1024.0, p.t_aire_s, p.canal, p.sf, p.pr_dbm)
                for p in (paquetes[k] for k in orden)
            ]
            self.assertTrue((rx(movidos, nivel=3) == n3[orden]).all())
            # Sólo importan las diferencias de potencia: +10 dB a todos no cambia nada.
            subidos = [PaqueteEnAire(p.t_inicio_s, p.t_aire_s, p.canal, p.sf, p.pr_dbm + 10) for p in paquetes]
            self.assertTrue((rx(subidos, nivel=3) == n3).all())


if __name__ == "__main__":
    unittest.main()

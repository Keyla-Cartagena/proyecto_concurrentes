"""Pruebas de la versión con multiprocessing (python_mp/paralelo.py).

El reparto entre procesos no cambia ninguna suma (cada grupo se calcula
entero en un solo proceso, en el mismo orden), así que se exige igualdad
BIT A BIT con la versión de un proceso, igual que en OpenMP."""

import numpy as np
import pytest

from python_mp.fuerzas import calcular_aceleraciones
from python_mp.paralelo import ProcesosBH
from python_mp.simulacion import calcular_fuerzas, en_orden_original, nuevo_estado, paso_leapfrog


def particulas(n, semilla=21):
    rng = np.random.default_rng(semilla)
    pos = rng.random((n, 3))
    k = n // 2  # mitad concentrada: costo por grupo desigual
    pos[:k] = 0.5 + 0.02 * (pos[:k] - 0.5)
    vel = 0.2 * (rng.random((n, 3)) - 0.5)
    masa = (1.0 + rng.random(n)) / n
    return pos, vel, masa


def referencia(n=3000):
    e = nuevo_estado(*particulas(n))
    inter = calcular_fuerzas(e, 0.5, 0.01)
    return e, inter


@pytest.mark.parametrize("procesos", [1, 2, 4, 8])
@pytest.mark.parametrize("estrategia", ["compartida", "local", "pipe"])
def test_igual_a_un_proceso(procesos, estrategia):
    e, inter_ref = referencia()
    with ProcesosBH(procesos, estrategia) as p:
        e2 = nuevo_estado(*particulas(3000))
        inter = calcular_fuerzas(e2, 0.5, 0.01, evaluar=p)
    assert np.array_equal(e2.acc, e.acc)
    assert np.array_equal(inter, inter_ref)


@pytest.mark.parametrize("bloque", [1, 7, 1000])
def test_reparto_estatico_y_bloques(bloque):
    e, _ = referencia()
    for reparto in ("estatico", "dinamico"):
        with ProcesosBH(3, "compartida", reparto, bloque) as p:
            acc, _ = p(e.arbol, e.pos, e.masa, 0.5, 0.01)
        assert np.array_equal(acc, e.acc)


@pytest.mark.parametrize("estrategia", ["compartida", "local", "pipe"])
def test_varios_pasos_iguales(estrategia):
    # Varios pasos con los mismos trabajadores: el árbol cambia de tamaño y
    # los bloques compartidos se reutilizan o se agrandan.
    pos, vel, masa = particulas(1500)
    uno = nuevo_estado(pos, vel, masa)
    calcular_fuerzas(uno, 0.5, 0.01)
    with ProcesosBH(4, estrategia) as p:
        varios = nuevo_estado(pos, vel, masa)
        calcular_fuerzas(varios, 0.5, 0.01, evaluar=p)
        for _ in range(5):
            paso_leapfrog(uno, 0.5, 0.01, 0.002)
            paso_leapfrog(varios, 0.5, 0.01, 0.002, evaluar=p)
        assert "calculo por trabajador (max)" in p.ultimos_tiempos
    assert np.array_equal(en_orden_original(varios, varios.pos), en_orden_original(uno, uno.pos))
    assert np.array_equal(en_orden_original(varios, varios.vel), en_orden_original(uno, uno.vel))


def test_mas_procesos_que_bloques():
    # 40 partículas = 3 grupos: con 8 procesos varios no reciben trabajo
    e = nuevo_estado(*particulas(40))
    calcular_fuerzas(e, 0.5, 0.01)
    for reparto in ("estatico", "dinamico"):
        with ProcesosBH(8, "compartida", reparto) as p:
            acc, _ = p(e.arbol, e.pos, e.masa, 0.5, 0.01)
        assert np.array_equal(acc, calcular_aceleraciones(e.arbol, e.pos, e.masa, 0.5, 0.01)[0])

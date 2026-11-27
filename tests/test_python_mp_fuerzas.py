"""Pruebas de las fuerzas por grupos en NumPy (python_mp/fuerzas.py)."""

import numpy as np
import pytest

from python_mp.fuerzas import calcular_aceleraciones, expandir_tramos
from python_mp.morton import calcular_caja, calcular_claves, ordenar_por_clave
from python_mp.octree import construir_octree
from reference.directa import aceleraciones_directas
from reference.verificar import errores_relativos


def preparar(pos, masa):
    """Ordena por Morton y construye el árbol (lo mismo que hace la simulación)."""
    origen, lado = calcular_caja(pos)
    claves = calcular_claves(pos, origen, lado)
    orden = ordenar_por_clave(claves)
    pos, masa = pos[orden], masa[orden]
    return pos, masa, construir_octree(pos, masa, claves[orden], origen, lado)


def particulas(n, tipo, semilla=5):
    rng = np.random.default_rng(semilla)
    pos = rng.random((n, 3))
    if tipo == "concentrado":
        k = int(0.9 * n)
        pos[:k] = 0.5 + 0.01 * (pos[:k] - 0.5)
    masa = (1.0 + rng.random(n)) / n
    return pos, masa


def test_expandir_tramos():
    r = expandir_tramos(np.array([3, 10, 7]), np.array([5, 10, 9]))
    assert r.tolist() == [3, 4, 7, 8]
    assert expandir_tramos(np.array([2]), np.array([2])).size == 0


@pytest.mark.parametrize("tipo", ["uniforme", "concentrado"])
@pytest.mark.parametrize("tam_grupo,lote", [(1, 3), (7, 2), (16, 4), (64, 1)])
def test_theta_cero_es_suma_directa(tipo, tam_grupo, lote):
    # 1000 no es múltiplo de 7, 16 ni 64: el último grupo queda incompleto
    pos, masa, arbol = preparar(*particulas(1000, tipo))
    acc, inter = calcular_aceleraciones(arbol, pos, masa, 0.0, 0.01, tam_grupo, lote)
    ref = aceleraciones_directas(pos, masa, 0.01)
    assert errores_relativos(acc, ref).max() < 1e-12
    assert np.all(inter == 999)  # con theta = 0 cada partícula ve a todas las demás


@pytest.mark.parametrize("tipo", ["uniforme", "concentrado"])
def test_theta_05_error_y_ahorro(tipo):
    pos, masa, arbol = preparar(*particulas(4000, tipo))
    acc, inter = calcular_aceleraciones(arbol, pos, masa, 0.5, 0.01)
    err = errores_relativos(acc, aceleraciones_directas(pos, masa, 0.01))
    assert np.percentile(err, 99) < 2e-2
    assert inter.mean() < 0.6 * 3999  # aproxima: muchas menos interacciones


def test_rangos_de_grupos_dan_lo_mismo():
    # Lo que hará cada proceso: calcular solo su rango de grupos
    pos, masa, arbol = preparar(*particulas(1500, "uniforme"))
    total, _ = calcular_aceleraciones(arbol, pos, masa, 0.5, 0.01, 16, 4)
    grupos = (1500 + 15) // 16
    partes = [calcular_aceleraciones(arbol, pos, masa, 0.5, 0.01, 16, 4, a, b)[0]
              for a, b in [(0, 30), (30, 31), (31, grupos)]]
    assert np.array_equal(np.concatenate(partes), total)


def test_sin_suavizado_no_da_nan():
    pos, masa, arbol = preparar(*particulas(300, "uniforme"))
    acc, _ = calcular_aceleraciones(arbol, pos, masa, 0.0, 0.0)
    assert np.all(np.isfinite(acc))
    assert errores_relativos(acc, aceleraciones_directas(pos, masa, 0.0)).max() < 1e-11


def test_una_y_dos_particulas():
    pos, masa, arbol = preparar(np.array([[0.2, 0.3, 0.4]]), np.array([1.0]))
    acc, inter = calcular_aceleraciones(arbol, pos, masa, 0.5, 0.01)
    assert acc.tolist() == [[0.0, 0.0, 0.0]] and inter.tolist() == [0]
    # Dos masas iguales a distancia 1 (eps = 0): aceleración 1 hacia la otra
    pos, masa, arbol = preparar(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), np.ones(2))
    acc, _ = calcular_aceleraciones(arbol, pos, masa, 0.5, 0.0)
    assert np.allclose(acc, [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], rtol=0, atol=1e-15)

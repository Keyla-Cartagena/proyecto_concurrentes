"""Pruebas de la curva de Morton y del octree en NumPy (python_mp)."""

import numpy as np
import pytest

from python_mp.morton import (MORTON_MAX, calcular_caja, calcular_claves, expandir_bits,
                              octante_en_nivel, ordenar_por_clave)
from python_mp.octree import construir_octree


def test_expandir_bits():
    v = np.array([0, 1, 2, 0b111, MORTON_MAX], dtype=np.uint32)
    esperado = [0, 1, 8, 0b1001001, 0x1249249249249249]
    assert expandir_bits(v).tolist() == esperado


def test_claves_de_esquinas():
    # Caja [0, 1]^3: la esquina mínima tiene clave 0 y la máxima todos los bits en 1
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.75, 0.25, 0.25]])
    origen, lado = calcular_caja(pos)
    claves = calcular_claves(pos, origen, lado)
    assert claves[0] == 0
    assert claves[1] == (1 << 63) - 1
    # (0.75, 0.25, 0.25) está en la mitad alta de x y baja de y, z: octante 4
    assert octante_en_nivel(claves, 0)[2] == 4


def test_caja_cubica():
    pos = np.array([[0.0, 0.0, 0.0], [2.0, 0.5, 0.1]])
    origen, lado = calcular_caja(pos)
    assert origen.tolist() == [0.0, 0.0, 0.0] and lado == 2.0
    assert calcular_caja(np.ones((3, 3)))[1] == 1.0  # todas en el mismo punto


def test_ordenamiento_estable():
    claves = np.array([5, 3, 5, 1, 3], dtype=np.uint64)
    assert ordenar_por_clave(claves).tolist() == [3, 1, 4, 0, 2]


def preparar(pos, masa, prof_max=21):
    origen, lado = calcular_caja(pos)
    claves = calcular_claves(pos, origen, lado)
    orden = ordenar_por_clave(claves)
    pos, masa, claves = pos[orden], masa[orden], claves[orden]
    return pos, masa, construir_octree(pos, masa, claves, origen, lado, prof_max)


def particulas(n, tipo, semilla=3):
    rng = np.random.default_rng(semilla)
    pos = rng.random((n, 3))
    if tipo == "concentrado":
        k = int(0.95 * n)
        pos[:k] = 0.5 + 0.01 * (pos[:k] - 0.5)
    elif tipo == "un_punto":
        pos[:] = 0.3
    masa = (1.0 + rng.random(n)) / n
    return pos, masa


def revisar(arbol, pos, masa, prof_max):
    """Mismas comprobaciones que tests/c/test_octree.c."""
    n = len(masa)
    a = arbol
    assert a.inicio[0] == 0 and a.fin[0] == n
    assert np.all(a.fin > a.inicio)  # ningún nodo vacío
    hoja = np.all(a.hijos == -1, axis=1)
    # Hoja: 1 partícula, o varias solo en la profundidad máxima
    varias = hoja & (a.fin - a.inicio > 1)
    if prof_max == 21:
        # con prof_max 21 solo pueden repetirse partículas en el mismo punto cuantizado
        assert np.all(a.lado[varias] <= a.lado[0] / 2 ** 20)
    # Cada partícula está en exactamente una hoja
    assert (a.fin[hoja] - a.inicio[hoja]).sum() == n
    for nodo in np.flatnonzero(~hoja):
        hijos = a.hijos[nodo]
        presentes = hijos[hijos >= 0]
        # los hijos cubren el tramo del padre, en orden y sin huecos
        assert a.inicio[presentes[0]] == a.inicio[nodo]
        assert a.fin[presentes[-1]] == a.fin[nodo]
        assert np.all(a.inicio[presentes[1:]] == a.fin[presentes[:-1]])
        assert np.all(a.lado[presentes] == a.lado[nodo] / 2)
        for o in np.flatnonzero(hijos >= 0):
            esperado = a.centro[nodo] + np.where([o & 4, o & 2, o & 1], 0.25, -0.25) * a.lado[nodo]
            assert np.allclose(a.centro[hijos[o]], esperado, rtol=0, atol=1e-12)
    # Masa y centro de masa de cada nodo frente al cálculo directo del tramo
    for nodo in range(a.num_nodos):
        tramo = slice(a.inicio[nodo], a.fin[nodo])
        m = masa[tramo].sum()
        com = (masa[tramo, None] * pos[tramo]).sum(axis=0) / m
        assert abs(a.masa[nodo] - m) <= 1e-12 * m
        assert np.allclose(a.com[nodo], com, rtol=0, atol=1e-12)


@pytest.mark.parametrize("tipo,n,prof_max", [
    ("uniforme", 3000, 21),
    ("concentrado", 3000, 21),
    ("concentrado", 3000, 4),
    ("un_punto", 500, 21),
    ("uniforme", 1, 21),
    ("uniforme", 2, 21),
])
def test_estructura_y_masas(tipo, n, prof_max):
    pos, masa = particulas(n, tipo)
    pos, masa, arbol = preparar(pos, masa, prof_max)
    revisar(arbol, pos, masa, prof_max)


def test_un_punto_por_octante():
    # 8 partículas, una en cada octante: raíz + 8 hojas
    pos = np.array([[x, y, z] for x in (0.1, 0.9) for y in (0.1, 0.9) for z in (0.1, 0.9)])
    _, _, arbol = preparar(pos, np.ones(8))
    assert arbol.num_nodos == 9
    assert sorted(arbol.hijos[0].tolist()) == list(range(1, 9))
    assert arbol.profundidad == 1


def test_profundidad_limitada():
    pos, masa = particulas(3000, "concentrado")
    _, _, arbol = preparar(pos, masa, prof_max=2)
    assert arbol.num_nodos <= 1 + 8 + 64
    assert arbol.profundidad <= 2

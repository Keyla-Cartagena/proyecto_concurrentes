"""Pruebas de la suma directa O(N^2) y de la energía."""

import numpy as np
import pytest

import reference.directa as directa
from data.formato import escribir_aceleraciones, leer_aceleraciones
from data.generador import generar


def aceleraciones_con_doble_ciclo(pos, masa, eps):
    """Versión lenta y obvia, escrita igual que la fórmula, para comparar."""
    n = len(masa)
    acc = np.zeros((n, 3))
    for i in range(n):
        for j in range(n):
            if i != j:
                d = pos[j] - pos[i]
                acc[i] += masa[j] * d / (d @ d + eps * eps) ** 1.5
    return acc


def test_una_particula_no_tiene_aceleracion():
    acc = directa.aceleraciones_directas(np.array([[0.3, 0.4, 0.5]]), np.array([1.0]))
    assert np.array_equal(acc, np.zeros((1, 3)))


def test_dos_particulas_sin_suavizado():
    # m1 = 1 en el origen, m2 = 2 en (1, 0, 0), distancia 1, eps = 0
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    masa = np.array([1.0, 2.0])
    acc = directa.aceleraciones_directas(pos, masa, eps=0.0)
    # a1 = m2 / d^2 hacia la derecha; a2 = m1 / d^2 hacia la izquierda
    assert np.allclose(acc, [[2.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])


def test_suavizado_reduce_la_fuerza():
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    masa = np.array([1.0, 1.0])
    acc = directa.aceleraciones_directas(pos, masa, eps=1.0)
    # |a| = m * d / (d^2 + eps^2)^(3/2) = 1 / 2^(3/2)
    assert np.isclose(acc[0, 0], 2.0 ** -1.5)


def test_direccion_hacia_la_otra_particula():
    pos = np.array([[0.2, 0.7, 0.1], [0.9, 0.3, 0.6]])
    masa = np.array([0.5, 0.5])
    acc = directa.aceleraciones_directas(pos, masa, eps=0.01)
    hacia_1 = pos[1] - pos[0]
    # mismo sentido: el coseno del ángulo es 1
    coseno = acc[0] @ hacia_1 / (np.linalg.norm(acc[0]) * np.linalg.norm(hacia_1))
    assert np.isclose(coseno, 1.0)


@pytest.mark.parametrize("dist", ["uniforme", "dos_cumulos", "concentrado"])
def test_igual_al_doble_ciclo(dist):
    pos, _, masa = generar(dist, 60)
    esperado = aceleraciones_con_doble_ciclo(pos, masa, 0.01)
    obtenido = directa.aceleraciones_directas(pos, masa, 0.01)
    assert np.allclose(obtenido, esperado, rtol=1e-12, atol=0.0)


def test_tercera_ley_de_newton():
    # Las fuerzas internas se cancelan: sum_i m_i a_i = 0
    pos, _, masa = generar("plummer", 2000)
    acc = directa.aceleraciones_directas(pos, masa)
    fuerza_neta = (masa[:, None] * acc).sum(axis=0)
    escala = np.sum(masa * np.linalg.norm(acc, axis=1))
    assert np.all(np.abs(fuerza_neta) < 1e-12 * escala)


def test_resultado_no_depende_del_tamano_de_bloque(monkeypatch):
    pos, vel, masa = generar("uniforme", 500)
    grande = directa.aceleraciones_directas(pos, masa)
    u_grande = directa.energia_potencial(pos, masa)
    monkeypatch.setattr(directa, "PARES_POR_BLOQUE", 1700)  # bloques de 3 filas
    assert np.allclose(directa.aceleraciones_directas(pos, masa), grande, rtol=1e-13, atol=0.0)
    assert np.isclose(directa.energia_potencial(pos, masa), u_grande, rtol=1e-13)


def test_energia_de_dos_particulas():
    pos = np.array([[0.0, 0.0, 0.0], [0.0, 3.0, 4.0]])  # distancia 5
    vel = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    masa = np.array([2.0, 3.0])
    eps = 0.5
    k = 0.5 * 2.0 * 1.0 + 0.5 * 3.0 * 4.0
    u = -2.0 * 3.0 / np.sqrt(25.0 + eps * eps)
    assert np.isclose(directa.energia_cinetica(vel, masa), k)
    assert np.isclose(directa.energia_potencial(pos, masa, eps), u)
    assert np.isclose(directa.energia_total(pos, vel, masa, eps), k + u)


def test_sin_nan_ni_infinitos_con_particulas_coincidentes():
    pos = np.array([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.1, 0.1, 0.1]])
    masa = np.array([1.0, 1.0, 1.0])
    acc = directa.aceleraciones_directas(pos, masa, eps=0.01)
    assert np.all(np.isfinite(acc))
    assert np.isfinite(directa.energia_potencial(pos, masa, 0.01))


def test_escribir_y_leer_aceleraciones(tmp_path):
    pos, _, masa = generar("uniforme", 100)
    acc = directa.aceleraciones_directas(pos, masa)
    ruta = tmp_path / "acc.txt"
    escribir_aceleraciones(ruta, acc)
    assert np.array_equal(leer_aceleraciones(ruta), acc)

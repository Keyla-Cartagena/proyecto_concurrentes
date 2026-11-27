"""Pruebas del paso de simulación en NumPy (python_mp/simulacion.py y bh.py)."""

import numpy as np
import pytest

from python_mp import bh
from python_mp.simulacion import Tiempos, calcular_fuerzas, en_orden_original, nuevo_estado, paso_leapfrog
from reference.directa import aceleraciones_directas, energia_total


def particulas(n, semilla=11):
    rng = np.random.default_rng(semilla)
    pos = rng.random((n, 3))
    vel = 0.3 * (rng.random((n, 3)) - 0.5)
    masa = (1.0 + rng.random(n)) / n
    return pos, vel, masa


def simular(pos, vel, masa, pasos, dt, theta, eps):
    e = nuevo_estado(pos, vel, masa)
    calcular_fuerzas(e, theta, eps)
    for _ in range(pasos):
        paso_leapfrog(e, theta, eps, dt)
    return e


def test_orbita_circular():
    # Dos masas de 0.5 a distancia 1 (eps = 0): cada una gira en un círculo
    # de radio 0.5 con rapidez sqrt(m / (2 d)) = 0.5 y período 2*pi.
    pos = np.array([[0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]])
    vel = np.array([[0.0, 0.5, 0.0], [0.0, -0.5, 0.0]])
    dt = 1e-3
    pasos = int(round((np.pi / 2) / dt))  # un cuarto de vuelta
    e = simular(pos, vel, np.array([0.5, 0.5]), pasos, dt, 0.5, 0.0)
    p = en_orden_original(e, e.pos)
    assert np.allclose(np.linalg.norm(p, axis=1), 0.5, atol=1e-6)
    # Después de un cuarto de vuelta la primera está en (0, 0.5, 0)
    assert np.allclose(p[0], [0.0, 0.5, 0.0], atol=1e-3)


def test_igual_a_leapfrog_con_suma_directa():
    # Con theta = 0 las fuerzas son exactas: el resultado debe ser el mismo
    # que un leapfrog escrito con la suma directa, en el orden del archivo.
    pos, vel, masa = particulas(300)
    dt, eps = 1e-3, 0.01
    e = simular(pos, vel, masa, 5, dt, 0.0, eps)

    p, v = pos.copy(), vel.copy()
    a = aceleraciones_directas(p, masa, eps)
    for _ in range(5):
        v += a * (dt / 2)
        p += v * dt
        a = aceleraciones_directas(p, masa, eps)
        v += a * (dt / 2)
    assert np.allclose(en_orden_original(e, e.pos), p, rtol=0, atol=1e-13)
    assert np.allclose(en_orden_original(e, e.vel), v, rtol=0, atol=1e-11)
    assert np.array_equal(en_orden_original(e, e.masa), masa)


def test_reversible():
    # Leapfrog es reversible: avanzar, invertir velocidades y avanzar lo mismo
    # vuelve al punto de partida (salvo redondeo).
    pos, vel, masa = particulas(200)
    e = simular(pos, vel, masa, 10, 1e-3, 0.0, 0.02)
    e.vel = -e.vel
    for _ in range(10):
        paso_leapfrog(e, 0.0, 0.02, 1e-3)
    assert np.allclose(en_orden_original(e, e.pos), pos, rtol=0, atol=1e-13)
    assert np.allclose(-en_orden_original(e, e.vel), vel, rtol=0, atol=1e-12)


def error_energia(dt, theta, tiempo=0.2):
    pos, vel, masa = particulas(200)
    eps = 0.05
    e0 = energia_total(pos, vel, masa, eps)
    e = simular(pos, vel, masa, int(round(tiempo / dt)), dt, theta, eps)
    return abs(energia_total(e.pos, e.vel, e.masa, eps) - e0) / abs(e0)


def test_energia_de_segundo_orden():
    # Con fuerzas exactas, el error de leapfrog es proporcional a dt^2:
    # al dividir dt entre 2 debe bajar unas 4 veces.
    cociente = error_energia(0.01, 0.0) / error_energia(0.005, 0.0)
    assert 3.5 < cociente < 4.5


def test_energia_con_arbol():
    assert error_energia(0.005, 0.5) < 5e-4  # medido: 7e-5


def test_programa_completo(tmp_path, capsys):
    pos, vel, masa = particulas(500)
    entrada = tmp_path / "p.txt"
    from data.formato import escribir_particulas, leer_aceleraciones, leer_particulas
    escribir_particulas(entrada, pos, vel, masa)
    bh.main([str(entrada), "--theta", "0", "--pasos", "3", "--energia", "1",
             "--salida", str(tmp_path / "acc.txt"), "--final", str(tmp_path / "fin.txt")])
    salida = capsys.readouterr().out
    assert "tiempo recorrido (fuerzas)" in salida and "energia paso     3" in salida
    # Aceleraciones iniciales en el orden del archivo
    acc = leer_aceleraciones(tmp_path / "acc.txt")
    assert np.allclose(acc, aceleraciones_directas(pos, masa, 0.01), rtol=1e-12, atol=0)
    assert np.array_equal(leer_particulas(tmp_path / "fin.txt")[2], masa)


def test_tiempos_por_fase():
    pos, vel, masa = particulas(300)
    t = Tiempos()
    e = nuevo_estado(pos, vel, masa)
    calcular_fuerzas(e, 0.5, 0.01, tiempos=t)
    paso_leapfrog(e, 0.5, 0.01, 1e-3, tiempos=t)
    assert t.orden > 0 and t.arbol > 0 and t.fuerzas > 0 and t.mover > 0

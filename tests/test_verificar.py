"""Pruebas del script de verificación."""

import subprocess
import sys

import numpy as np
import pytest

from data.formato import escribir_aceleraciones, escribir_particulas
from data.generador import generar
from reference.directa import aceleraciones_directas
from reference.verificar import errores_relativos, resumir


def test_iguales_dan_error_cero():
    acc = np.random.default_rng(1).normal(size=(100, 3))
    r = resumir(errores_relativos(acc, acc))
    assert r["mediana"] == r["p99"] == r["maximo"] == 0.0


def test_error_conocido():
    ref = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 4.0]])
    acc = ref.copy()
    acc[0, 0] = 1.1  # 10 % de error
    acc[1, 1] = 2.02  # 1 % de error
    err = errores_relativos(acc, ref)
    assert np.allclose(err, [0.10, 0.01, 0.0])
    r = resumir(err)
    assert np.isclose(r["mediana"], 0.01)
    assert np.isclose(r["maximo"], 0.10)
    assert r["peor_particula"] == 0


def test_referencia_cero_usa_error_absoluto():
    err = errores_relativos(np.array([[0.0, 0.0, 0.5]]), np.zeros((1, 3)))
    assert np.allclose(err, [0.5])


def test_formas_distintas():
    with pytest.raises(ValueError):
        errores_relativos(np.zeros((3, 3)), np.zeros((4, 3)))


def correr(*args):
    return subprocess.run([sys.executable, "-m", "reference.verificar", *map(str, args)],
                          capture_output=True, text=True)


def test_consola_contra_suma_directa_y_tolerancia(tmp_path):
    pos, vel, masa = generar("dos_cumulos", 300)
    particulas = tmp_path / "p.txt"
    escribir_particulas(particulas, pos, vel, masa)

    exacto = tmp_path / "exacto.txt"
    escribir_aceleraciones(exacto, aceleraciones_directas(pos, masa))
    malo = tmp_path / "malo.txt"
    escribir_aceleraciones(malo, 1.05 * aceleraciones_directas(pos, masa))  # 5 % de error en todas

    ok = correr(particulas, exacto, "--tol-p99", "1e-10")
    assert ok.returncode == 0, ok.stdout + ok.stderr

    falla = correr(particulas, malo, "--tol-p99", "0.01")
    assert falla.returncode == 1
    assert "FALLA" in falla.stdout

    csv_ruta = tmp_path / "res.csv"
    correr(particulas, malo, "--referencia", exacto, "--csv", csv_ruta, "--etiqueta", "prueba")
    filas = csv_ruta.read_text(encoding="utf-8").strip().splitlines()
    assert filas[0].startswith("etiqueta,n,mediana")
    assert filas[1].startswith("prueba,300,0.05")

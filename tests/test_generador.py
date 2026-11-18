"""Pruebas del generador y del formato de archivos.

Ejecutar desde la raíz del proyecto:  python -m pytest -v
"""

import numpy as np
import pytest

from data.formato import escribir_particulas, leer_particulas
from data.generador import DISTRIBUCIONES, generar


@pytest.mark.parametrize("dist", sorted(DISTRIBUCIONES))
@pytest.mark.parametrize("n", [1, 100, 1000, 5000])
def test_forma_y_masas(dist, n):
    pos, vel, masa = generar(dist, n)
    assert pos.shape == (n, 3)
    assert vel.shape == (n, 3)
    assert masa.shape == (n,)
    assert np.all(masa > 0)
    assert np.isclose(masa.sum(), 1.0)  # masa total 1
    assert np.all(np.isfinite(pos)) and np.all(np.isfinite(vel))


@pytest.mark.parametrize("dist", sorted(DISTRIBUCIONES))
def test_semilla_reproducible(dist):
    a = generar(dist, 1000, semilla=42)
    b = generar(dist, 1000, semilla=42)
    c = generar(dist, 1000, semilla=43)
    for x, y in zip(a, b):
        assert np.array_equal(x, y)  # misma semilla -> mismos datos
    assert not np.array_equal(a[0], c[0])  # otra semilla -> otros datos


def test_uniforme_dentro_del_cubo_y_en_reposo():
    pos, vel, _ = generar("uniforme", 10000)
    assert pos.min() >= 0.0 and pos.max() < 1.0
    assert np.all(vel == 0.0)


def test_concentrado_tiene_95_por_ciento_en_cubo_pequeno():
    pos, _, _ = generar("concentrado", 10000)
    dentro = np.all(np.abs(pos - 0.5) <= 0.005, axis=1)
    # 95 % por construcción, más las del resto que caigan ahí por azar (casi ninguna)
    assert 0.95 <= dentro.mean() < 0.951


def test_dos_cumulos_se_acercan():
    pos, vel, _ = generar("dos_cumulos", 10000)
    izquierda = pos[:, 0] < 0.5
    # el cúmulo de la izquierda se mueve a la derecha y viceversa
    assert np.mean(vel[izquierda, 0] > 0) > 0.95
    assert np.mean(vel[~izquierda, 0] < 0) > 0.95


def test_plummer_es_denso_en_el_centro():
    pos, _, _ = generar("plummer", 10000)
    r = np.linalg.norm(pos - 0.5, axis=1)
    # Para Plummer con a = 0.05, la mitad de la masa está dentro de r ≈ 1.305 a
    assert 0.45 < np.mean(r < 1.305 * 0.05) < 0.55


def test_distribucion_desconocida():
    with pytest.raises(ValueError):
        generar("galaxia", 100)


def test_escribir_y_leer_es_exacto(tmp_path):
    pos, vel, masa = generar("dos_cumulos", 500)
    ruta = tmp_path / "particulas.txt"
    escribir_particulas(ruta, pos, vel, masa)

    pos2, vel2, masa2 = leer_particulas(ruta)
    # con 17 cifras significativas la lectura recupera exactamente el mismo double
    assert np.array_equal(pos, pos2)
    assert np.array_equal(vel, vel2)
    assert np.array_equal(masa, masa2)

    # el archivo tiene N filas y 7 columnas
    filas = ruta.read_text().strip().splitlines()
    assert len(filas) == 500
    assert all(len(f.split()) == 7 for f in filas)


def test_leer_rechaza_masa_negativa(tmp_path):
    ruta = tmp_path / "malo.txt"
    ruta.write_text("0 0 0 0 0 0 -1\n")
    with pytest.raises(ValueError):
        leer_particulas(ruta)


def test_leer_rechaza_columnas_incorrectas(tmp_path):
    ruta = tmp_path / "malo.txt"
    ruta.write_text("0 0 0 0 0 0\n")
    with pytest.raises(ValueError):
        leer_particulas(ruta)

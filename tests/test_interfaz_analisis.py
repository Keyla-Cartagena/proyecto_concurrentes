import numpy as np

from visual.analisis import celdas_del_octree, leer_metricas, tramos_morton


def test_leer_metricas():
    texto = ("octree: 7485 nodos, profundidad 14, masa raíz 1\n"
             "interacciones por partícula: promedio 725.4, máximo 1281 (suma directa: 4999)\n"
             "tiempo total de los pasos: 0.0619 s  (0.0062 s por paso)\n")
    m = leer_metricas(texto)
    assert m["t_paso"] == 0.0062
    assert m["interacciones"] == (725.4, 1281)
    assert m["octree"] == (7485, 14)


def test_leer_metricas_sin_datos():
    assert leer_metricas("nada") == {}


def test_tramos_morton_iguales():
    pos = np.random.default_rng(1).random((800, 3))
    assert np.bincount(tramos_morton(pos, 8)).tolist() == [100] * 8


def test_celdas_nivel_1():
    pos = np.random.default_rng(1).random((500, 3))
    celdas = celdas_del_octree(pos, 1)
    # los 8 octantes se ven como 4 cuadrados en el plano xy
    assert len(celdas) == 4

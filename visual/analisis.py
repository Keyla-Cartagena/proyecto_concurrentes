"""Cálculos de apoyo para la interfaz (sin ventana, para poder probarlos).

Nada de esto cambia la simulación: solo lee posiciones y la salida de texto
de los programas.
"""

import re

import numpy as np

from python_mp.morton import calcular_caja, calcular_claves, ordenar_por_clave
from python_mp.octree import construir_octree


def leer_metricas(texto):
    """Saca de la salida de cualquier versión los números que se muestran.

    Devuelve solo los que aparecen (MPI, por ejemplo, no imprime el octree)."""
    patrones = {
        "t_paso": r"\(([\d.]+) s por paso\)",
        "interacciones": r"interacciones por partícula: promedio ([\d.]+), máximo (\d+)",
        "octree": r"octree: (\d+) nodos, profundidad (\d+)",
    }
    metricas = {}
    for nombre, patron in patrones.items():
        encontrado = re.search(patron, texto)
        if encontrado:
            valores = tuple(float(v) for v in encontrado.groups())
            metricas[nombre] = valores[0] if len(valores) == 1 else valores
    return metricas


def tramos_morton(pos, partes):
    """Para cada partícula, en cuál de `partes` tramos de la curva de Morton cae.

    Los tramos tienen la misma CANTIDAD de partículas. MPI los corta por costo,
    así que sus fronteras reales son parecidas pero no idénticas."""
    origen, lado = calcular_caja(pos)
    orden = ordenar_por_clave(calcular_claves(pos, origen, lado))
    tramo = np.empty(len(pos), dtype=np.int64)
    tramo[orden] = np.arange(len(pos)) * partes // len(pos)
    return tramo


def celdas_del_octree(pos, nivel):
    """Cuadrados (x, y, lado) del octree hasta `nivel`, proyectados en el plano xy.

    Se construye el mismo árbol que usa la versión de Python y se toman las
    celdas de ese nivel y las hojas que quedaron más arriba."""
    origen, lado_caja = calcular_caja(pos)
    claves = calcular_claves(pos, origen, lado_caja)
    orden = ordenar_por_clave(claves)
    arbol = construir_octree(pos[orden], np.ones(len(pos)), claves[orden], origen, lado_caja, nivel)
    lado = arbol.lado[arbol.es_hoja]
    esquina = arbol.centro[arbol.es_hoja, :2] - lado[:, None] / 2
    # Celdas con distinta z se ven una encima de otra: se dibuja una sola
    return np.unique(np.column_stack([esquina, lado]), axis=0)

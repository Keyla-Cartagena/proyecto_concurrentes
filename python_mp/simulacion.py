"""
Un paso de la simulación en NumPy: las mismas fases que c_common/simulacion.c.

    calcular_fuerzas:  caja + claves Morton + ordenamiento  (fase "orden")
                       construcción del octree               (fase "arbol")
                       recorrido por grupos                  (fase "fuerzas")
    paso_leapfrog:     kick dt/2, drift dt, calcular_fuerzas, kick dt/2

Las partículas se reordenan por Morton en cada paso. `orden[k]` es la fila
del archivo original de la partícula que está en la posición k; con él se
escriben los resultados en el orden del archivo.

El cálculo de las aceleraciones se recibe como una función (`evaluar`): la
versión de un proceso usa calcular_aceleraciones directamente y la versión
con multiprocessing pasa la suya, que reparte los grupos entre procesos.
El resto del paso es igual en las dos.
"""

import time
from dataclasses import dataclass, field

import numpy as np

from python_mp.fuerzas import calcular_aceleraciones
from python_mp.morton import MORTON_NIVELES, calcular_caja, calcular_claves, ordenar_por_clave
from python_mp.octree import construir_octree


@dataclass
class Estado:
    """Arreglos de las partículas (no un objeto por partícula)."""
    pos: np.ndarray     # (N, 3)
    vel: np.ndarray     # (N, 3)
    masa: np.ndarray    # (N,)
    orden: np.ndarray   # (N,) fila original de cada partícula
    acc: np.ndarray = None   # (N, 3), en el orden actual
    arbol: object = None     # último octree construido


@dataclass
class Tiempos:
    orden: float = 0.0
    arbol: float = 0.0
    fuerzas: float = 0.0
    mover: float = 0.0
    extra: dict = field(default_factory=dict)  # fases propias de cada versión paralela


def nuevo_estado(pos, vel, masa):
    n = len(masa)
    return Estado(pos=np.array(pos, dtype=np.float64), vel=np.array(vel, dtype=np.float64),
                  masa=np.array(masa, dtype=np.float64), orden=np.arange(n))


def evaluar_un_proceso(arbol, pos, masa, theta, eps):
    """Aceleraciones de todas las partículas en este mismo proceso."""
    return calcular_aceleraciones(arbol, pos, masa, theta, eps)


def calcular_fuerzas(e, theta, eps, prof_max=MORTON_NIVELES, tiempos=None, evaluar=evaluar_un_proceso):
    """Reordena por Morton, construye el árbol y calcula e.acc.

    Devuelve las interacciones de cada partícula (su costo)."""
    t0 = time.perf_counter()
    origen, lado = calcular_caja(e.pos)
    claves = calcular_claves(e.pos, origen, lado)
    indices = ordenar_por_clave(claves)
    # La partícula que queda en k estaba en indices[k]
    e.pos, e.vel, e.masa = e.pos[indices], e.vel[indices], e.masa[indices]
    e.orden = e.orden[indices]
    claves = claves[indices]
    t1 = time.perf_counter()

    if getattr(evaluar, "construye_arbol", False):
        # Estrategia de reconstrucción local: el árbol lo construye cada
        # proceso trabajador, así que aquí no se construye.
        e.arbol = None
        t2 = time.perf_counter()
        e.acc, interacciones = evaluar(None, e.pos, e.masa, theta, eps,
                                       datos_arbol=(claves, origen, lado, prof_max))
    else:
        e.arbol = construir_octree(e.pos, e.masa, claves, origen, lado, prof_max)
        t2 = time.perf_counter()
        e.acc, interacciones = evaluar(e.arbol, e.pos, e.masa, theta, eps)
    t3 = time.perf_counter()

    if tiempos is not None:
        tiempos.orden += t1 - t0
        tiempos.arbol += t2 - t1
        tiempos.fuerzas += t3 - t2
        # Desglose propio de la versión paralela (comunicación, desbalance...)
        for nombre, valor in getattr(evaluar, "ultimos_tiempos", {}).items():
            tiempos.extra[nombre] = tiempos.extra.get(nombre, 0.0) + valor
    return interacciones


def paso_leapfrog(e, theta, eps, dt, prof_max=MORTON_NIVELES, tiempos=None, evaluar=evaluar_un_proceso):
    """Un paso KDK. e.acc debe tener las fuerzas del comienzo del paso."""
    t0 = time.perf_counter()
    e.vel += e.acc * (dt / 2)   # kick
    e.pos += e.vel * dt         # drift
    t1 = time.perf_counter()

    # Aquí cambia el orden de las partículas; acc se recalcula entera en el
    # orden nuevo, así que no hace falta permutar la vieja.
    calcular_fuerzas(e, theta, eps, prof_max, tiempos, evaluar)

    t2 = time.perf_counter()
    e.vel += e.acc * (dt / 2)   # kick
    t3 = time.perf_counter()
    if tiempos is not None:
        tiempos.mover += (t1 - t0) + (t3 - t2)


def en_orden_original(e, arreglo):
    """Pasa un arreglo del orden actual (Morton) al orden del archivo."""
    salida = np.empty_like(arreglo)
    salida[e.orden] = arreglo
    return salida

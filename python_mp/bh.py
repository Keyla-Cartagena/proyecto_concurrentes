"""
Barnes-Hut en Python + NumPy: el mismo programa que secuencial/main.c.

1. Lee las partículas.
2. Calcula las fuerzas iniciales (orden Morton, octree y recorrido por grupos).
3. Avanza --pasos pasos con leapfrog KDK.
4. Opcional: energía exacta cada --energia pasos, aceleraciones iniciales
   (--salida) y estado final (--final), en el orden del archivo.

Uso (desde la raíz del proyecto):
    python -m python_mp.bh data/generated/uniforme_20000.txt --pasos 10 --energia 5
"""

import argparse
import functools
import time

from data.formato import escribir_aceleraciones, escribir_particulas, leer_particulas
from python_mp.fuerzas import GRUPOS_POR_LOTE, TAM_GRUPO, calcular_aceleraciones
from python_mp.morton import MORTON_NIVELES
from python_mp.simulacion import (Tiempos, calcular_fuerzas, en_orden_original, nuevo_estado,
                                  paso_leapfrog)
from reference.directa import energia_cinetica, energia_potencial


def crear_parser(descripcion="Barnes-Hut en Python + NumPy"):
    p = argparse.ArgumentParser(description=descripcion)
    p.add_argument("entrada", help="archivo de partículas (N x 7)")
    p.add_argument("--theta", type=float, default=0.5, help="criterio de apertura (defecto 0.5)")
    p.add_argument("--eps", type=float, default=0.01, help="suavizado gravitacional (defecto 0.01)")
    p.add_argument("--dt", type=float, default=0.001, help="paso de tiempo (defecto 0.001)")
    p.add_argument("--pasos", type=int, default=0, help="pasos de leapfrog; 0 = solo fuerzas")
    p.add_argument("--prof-max", type=int, default=MORTON_NIVELES, help="profundidad máxima del octree (1..21)")
    p.add_argument("--tam-grupo", type=int, default=TAM_GRUPO, help="partículas por grupo del recorrido")
    p.add_argument("--lote", type=int, default=GRUPOS_POR_LOTE, help="grupos por lote")
    p.add_argument("--energia", type=int, default=0, help="energía exacta O(N^2) cada K pasos; 0 = no")
    p.add_argument("--salida", help="escribe las aceleraciones iniciales (N x 3)")
    p.add_argument("--final", help="escribe el estado final (N x 7, orden del archivo)")
    return p


def leer_argumentos(argv=None, parser=None):
    p = parser or crear_parser()
    a = p.parse_args(argv)
    if (a.theta < 0 or a.eps < 0 or a.dt <= 0 or a.pasos < 0 or a.energia < 0 or a.tam_grupo < 1
            or a.lote < 1 or not 1 <= a.prof_max <= MORTON_NIVELES):
        p.error("parámetro fuera de rango")
    return a


def imprimir_energia(e, eps, paso, dt, e0):
    k = energia_cinetica(e.vel, e.masa)
    u = energia_potencial(e.pos, e.masa, eps)
    total = k + u
    error = 0.0 if e0 == 0.0 else (total - e0) / abs(e0)
    print(f"energia paso {paso:5d}  t {paso * dt:.5f}  K {k:.10f}  U {u:.10f}  E {total:.12f}  "
          f"error relativo {error:+.3e}", flush=True)
    return total


def simular(a, evaluar, encabezado=""):
    """Todo el programa con una función de evaluación dada (la usa también
    la versión con multiprocessing)."""
    print(f"theta {a.theta}  eps {a.eps}  dt {a.dt}  pasos {a.pasos}  prof_max {a.prof_max}  "
          f"grupo {a.tam_grupo}  lote {a.lote}{encabezado}")
    t0 = time.perf_counter()
    e = nuevo_estado(*leer_particulas(a.entrada))
    t_lectura = time.perf_counter() - t0
    n = len(e.masa)

    inicial = Tiempos()
    inter = calcular_fuerzas(e, a.theta, a.eps, a.prof_max, inicial, evaluar)
    print(f"N = {n}")
    if e.arbol is not None:  # con reconstrucción local el árbol está en los trabajadores
        print(f"octree: {e.arbol.num_nodos} nodos, profundidad {e.arbol.profundidad}, "
              f"masa raíz {e.arbol.masa[0]:.15g}")
    print(f"interacciones por partícula: promedio {inter.mean():.1f}, máximo {inter.max()} (suma directa: {n - 1})")
    print(f"tiempo lectura: {t_lectura:.4f} s")
    print(f"tiempo claves Morton + ordenamiento: {inicial.orden:.4f} s")
    print(f"tiempo construcción del octree: {inicial.arbol:.4f} s")
    print(f"tiempo recorrido (fuerzas): {inicial.fuerzas:.4f} s")
    for nombre, valor in inicial.extra.items():
        print(f"tiempo {nombre}: {valor:.4f} s")

    if a.salida:
        escribir_aceleraciones(a.salida, en_orden_original(e, e.acc))
        print(f"aceleraciones -> {a.salida}")

    if a.pasos > 0:
        e0 = imprimir_energia(e, a.eps, 0, a.dt, 0.0) if a.energia > 0 else 0.0
        pasos = Tiempos()
        t_inicio = time.perf_counter()
        for s in range(1, a.pasos + 1):
            paso_leapfrog(e, a.theta, a.eps, a.dt, a.prof_max, pasos, evaluar)
            if a.energia > 0 and (s % a.energia == 0 or s == a.pasos):
                pausa = time.perf_counter()  # la energía no cuenta en el tiempo
                imprimir_energia(e, a.eps, s, a.dt, e0)
                t_inicio += time.perf_counter() - pausa
        t_total = time.perf_counter() - t_inicio
        print(f"pasos: {a.pasos}  (dt {a.dt:g}, tiempo simulado {a.pasos * a.dt:g})")
        print(f"tiempo total de los pasos: {t_total:.4f} s  ({t_total / a.pasos:.4f} s por paso)")
        extra = "".join(f" | {k} {v:.4f} s" for k, v in pasos.extra.items())
        print(f"  orden Morton {pasos.orden:.4f} s | árbol {pasos.arbol:.4f} s | fuerzas {pasos.fuerzas:.4f} s"
              f" | kick+drift {pasos.mover:.4f} s{extra}")

    if a.final:
        escribir_particulas(a.final, en_orden_original(e, e.pos), en_orden_original(e, e.vel),
                            en_orden_original(e, e.masa))
        print(f"estado final -> {a.final}")
    return e


def main(argv=None):
    a = leer_argumentos(argv)
    # Un solo proceso: calcular_aceleraciones con el grupo y el lote elegidos
    evaluar = functools.partial(calcular_aceleraciones, tam_grupo=a.tam_grupo, grupos_por_lote=a.lote)
    simular(a, evaluar)


if __name__ == "__main__":
    main()

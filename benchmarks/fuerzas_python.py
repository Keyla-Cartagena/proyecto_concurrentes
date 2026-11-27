"""Tiempo de las fuerzas por grupos en NumPy (un solo proceso) según el
tamaño de grupo y de lote. Guarda una fila por corrida en un CSV.

Uso (desde la raíz del proyecto):
    python -m benchmarks.fuerzas_python
    python -m benchmarks.fuerzas_python --dist uniforme --combinaciones 16x4,8x8 --repeticiones 1
"""

import argparse
import csv
import os
import time

from data.formato import leer_particulas
from data.generador import generar
from python_mp.fuerzas import calcular_aceleraciones
from python_mp.morton import calcular_caja, calcular_claves, ordenar_por_clave
from python_mp.octree import construir_octree


def cargar(dist, n, con_velocidades=False):
    ruta = f"data/generated/{dist}_{n}.txt"
    if os.path.exists(ruta):
        pos, vel, masa = leer_particulas(ruta)
    else:
        pos, vel, masa = generar(dist, n)
    return (pos, vel, masa) if con_velocidades else (pos, masa)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dist", default="uniforme,dos_cumulos,concentrado,plummer")
    parser.add_argument("--n", type=int, default=200_000)
    parser.add_argument("--combinaciones", default="8x16,16x4,16x8,32x8", help="tam_grupo x grupos_por_lote")
    parser.add_argument("--repeticiones", type=int, default=3)
    parser.add_argument("--theta", type=float, default=0.5)
    parser.add_argument("--eps", type=float, default=0.01)
    parser.add_argument("--csv", default="benchmarks/resultados/fuerzas_python.csv")
    args = parser.parse_args()

    nuevo = not os.path.exists(args.csv)
    with open(args.csv, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(["distribucion", "n", "tam_grupo", "grupos_por_lote", "repeticion",
                        "t_fuerzas", "interacciones_promedio"])
        for dist in args.dist.split(","):
            pos, masa = cargar(dist, args.n)
            origen, lado = calcular_caja(pos)
            claves = calcular_claves(pos, origen, lado)
            orden = ordenar_por_clave(claves)
            pos, masa = pos[orden], masa[orden]
            arbol = construir_octree(pos, masa, claves[orden], origen, lado)
            for combo in args.combinaciones.split(","):
                tam_grupo, lote = map(int, combo.split("x"))
                for rep in range(1, args.repeticiones + 1):
                    t = time.perf_counter()
                    _, inter = calcular_aceleraciones(arbol, pos, masa, args.theta, args.eps, tam_grupo, lote)
                    t = time.perf_counter() - t
                    w.writerow([dist, args.n, tam_grupo, lote, rep, f"{t:.4f}", f"{inter.mean():.1f}"])
                    f.flush()
                    print(f"{dist:12s} grupo {tam_grupo:3d} lote {lote:2d} rep {rep}: {t:6.2f} s  "
                          f"interacciones {inter.mean():.0f}", flush=True)


if __name__ == "__main__":
    main()

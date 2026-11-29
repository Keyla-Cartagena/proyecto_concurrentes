"""Escalado de la versión Python con multiprocessing: una evaluación completa
de fuerzas (orden Morton + árbol + fuerzas) con 1..P procesos y las tres
estrategias para llevar el árbol a los procesos. Una fila por corrida en un CSV.

La base ("un_proceso") es bh.py sin trabajadores: todo en el proceso principal.

Uso (desde la raíz del proyecto):
    python -m benchmarks.escalado_python
    python -m benchmarks.escalado_python --dist plummer --procesos 16,24,32 --estrategias compartida \
        --csv benchmarks/resultados/sobresuscripcion_python.csv

Con muchos procesos (48) Windows puede quedarse sin memoria virtual, porque cada
trabajador es un intérprete con NumPy y su biblioteca BLAS reserva memoria por hilo.
Las fuerzas no usan BLAS, así que se usa un hilo de BLAS por proceso: ProcesosBH
(python_mp/paralelo.py) fija OPENBLAS_NUM_THREADS=1 antes de crear los trabajadores.
La sobresuscripción se midió con:
    python -m benchmarks.escalado_python --dist uniforme,plummer,concentrado --procesos 8,16,24,32,48 \
        --estrategias compartida --sin-base --csv benchmarks/resultados/sobresuscripcion_python.csv
"""

import argparse
import csv
import os

from benchmarks.fuerzas_python import cargar
from python_mp.paralelo import ProcesosBH
from python_mp.simulacion import Tiempos, calcular_fuerzas, evaluar_un_proceso, nuevo_estado

COLUMNAS = ["distribucion", "n", "procesos", "estrategia", "reparto", "repeticion", "t_orden", "t_arbol",
            "t_fuerzas", "t_total", "t_enviar", "t_arbol_trabajadores", "t_calculo_max", "t_calculo_min",
            "t_espera"]


def medir(pos, vel, masa, evaluar):
    e = nuevo_estado(pos, vel, masa)
    t = Tiempos()
    calcular_fuerzas(e, 0.5, 0.01, tiempos=t, evaluar=evaluar)
    x = t.extra
    return [t.orden, t.arbol, t.fuerzas, t.orden + t.arbol + t.fuerzas,
            x.get("enviar o publicar", 0.0), x.get("arbol en trabajadores (max)", 0.0),
            x.get("calculo por trabajador (max)", 0.0), x.get("calculo por trabajador (min)", 0.0),
            x.get("espera y recogida", 0.0)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dist", default="uniforme,plummer,concentrado")
    parser.add_argument("--n", type=int, default=200_000)
    parser.add_argument("--procesos", default="1,2,4,8,16")
    parser.add_argument("--estrategias", default="compartida,local,pipe")
    parser.add_argument("--reparto", default="dinamico")
    parser.add_argument("--repeticiones", type=int, default=3)
    parser.add_argument("--sin-base", action="store_true", help="no medir la base de un proceso")
    parser.add_argument("--csv", default="benchmarks/resultados/escalado_python.csv")
    args = parser.parse_args()

    nuevo = not os.path.exists(args.csv)
    with open(args.csv, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(COLUMNAS)

        def fila(dist, procesos, estrategia, rep, valores):
            w.writerow([dist, args.n, procesos, estrategia, args.reparto, rep] + [f"{v:.4f}" for v in valores])
            f.flush()
            print(f"{dist:12s} {estrategia:11s} P={procesos:2d} rep {rep}: total {valores[3]:7.2f} s  "
                  f"(fuerzas {valores[2]:.2f}, calculo max/min {valores[6]:.2f}/{valores[7]:.2f})", flush=True)

        for dist in args.dist.split(","):
            pos, vel, masa = cargar(dist, args.n, con_velocidades=True)
            if not args.sin_base:
                for rep in range(1, args.repeticiones + 1):
                    fila(dist, 1, "un_proceso", rep, medir(pos, vel, masa, evaluar=evaluar_un_proceso))
            for estrategia in args.estrategias.split(","):
                for procesos in map(int, args.procesos.split(",")):
                    # Los mismos trabajadores para las repeticiones (se crean una vez, como en la simulación)
                    with ProcesosBH(procesos, estrategia, args.reparto) as trabajadores:
                        for rep in range(1, args.repeticiones + 1):
                            fila(dist, procesos, estrategia, rep, medir(pos, vel, masa, trabajadores))


if __name__ == "__main__":
    main()

"""Animación de las partículas a partir de archivos N x 7 (uno por cuadro).

Los cuadros salen de cualquier versión (ver visual/cuadros.py). Este script
solo lee posiciones y las dibuja: no calcula nada de la física.

Uso (desde la raíz del proyecto):
    python -m visual.animar data/generated/cuadros/cuadro_*.txt
    python -m visual.animar data/generated/cuadros/cuadro_*.txt --vista 2d
    python -m visual.animar data/generated/cuadros/cuadro_*.txt --guardar plummer.gif

En 3D la figura se puede girar con el ratón mientras corre.
"""

import argparse
import glob

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from data.formato import leer_particulas


def limites(cuadros):
    """Un cubo que contiene a casi todas las partículas en todos los cuadros.
    Se usan los percentiles 1 y 99 para que unas pocas partículas lejanas
    (la cola de Plummer) no dejen el cúmulo como un punto en el centro."""
    todas = np.concatenate(cuadros)
    bajo = np.percentile(todas, 1, axis=0)
    alto = np.percentile(todas, 99, axis=0)
    centro = (bajo + alto) / 2
    mitad = (alto - bajo).max() / 2 * 1.1
    return centro - mitad, centro + mitad


def main(argv=None):
    p = argparse.ArgumentParser(description="Anima las posiciones de varios archivos N x 7")
    p.add_argument("archivos", nargs="+", help="un archivo por cuadro, en orden")
    p.add_argument("--vista", choices=["3d", "2d"], default="3d", help="3d o proyección en el plano xy")
    p.add_argument("--intervalo", type=int, default=60, help="milisegundos entre cuadros")
    p.add_argument("--tam", type=float, default=1.0, help="tamaño de cada punto")
    p.add_argument("--guardar", help="guarda la animación en un .gif en lugar de mostrarla")
    a = p.parse_args(argv)

    # En Windows el comodín * no lo expande la consola: se expande aquí
    archivos = sorted(f for patron in a.archivos for f in (glob.glob(patron) or [patron]))
    cuadros = [leer_particulas(f)[0] for f in archivos]
    print(f"{len(cuadros)} cuadros, N = {len(cuadros[0])}")
    lo, hi = limites(cuadros)

    fig = plt.figure(figsize=(7, 7))
    if a.vista == "3d":
        ax = fig.add_subplot(projection="3d")
        puntos = ax.scatter(*cuadros[0].T, s=a.tam, alpha=0.6)
        ax.set_zlim(lo[2], hi[2])
        ax.set_zlabel("z")
    else:
        ax = fig.add_subplot()
        puntos = ax.scatter(cuadros[0][:, 0], cuadros[0][:, 1], s=a.tam, alpha=0.6)
        ax.set_aspect("equal")
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    titulo = ax.set_title("")

    def dibujar(i):
        pos = cuadros[i]
        if a.vista == "3d":
            puntos._offsets3d = (pos[:, 0], pos[:, 1], pos[:, 2])
        else:
            puntos.set_offsets(pos[:, :2])
        titulo.set_text(f"cuadro {i} de {len(cuadros) - 1}")
        return puntos, titulo

    anim = FuncAnimation(fig, dibujar, frames=len(cuadros), interval=a.intervalo)
    if a.guardar:
        anim.save(a.guardar, writer=PillowWriter(fps=1000 // a.intervalo))
        print(f"animación -> {a.guardar}")
    else:
        plt.show()


if __name__ == "__main__":
    main()

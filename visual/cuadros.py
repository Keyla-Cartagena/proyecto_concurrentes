"""Genera los cuadros de una animación con cualquiera de las versiones.

Todas las versiones leen un archivo N x 7 y, con --final, escriben el estado
final en el mismo formato. Basta entonces con encadenar corridas cortas:

    cuadro_000 = archivo inicial
    cuadro_001 = programa(cuadro_000, --pasos K)
    cuadro_002 = programa(cuadro_001, --pasos K)
    ...

Uso (desde la raíz del proyecto):
    python -m visual.cuadros data/generated/plummer_5000.txt --cuadros 60 --pasos 5
    python -m visual.cuadros data/generated/dos_cumulos_5000.txt --programa "wsl ./openmp/bh_openmp"
    python -m visual.cuadros data/generated/plummer_5000.txt --programa "wsl mpirun -np 4 ./mpi/bh_mpi"

Después:  python -m visual.animar data/generated/cuadros/cuadro_*.txt

Nota: leapfrog KDK empieza y termina cada corrida sincronizado (posición y
velocidad en el mismo instante), así que encadenar corridas da lo mismo que una
sola corrida larga (con la versión de Python: 2 + 2 pasos = 4 pasos, diferencia 0).
"""

import argparse
import os
import shlex
import shutil
import subprocess
import sys


def main(argv=None):
    p = argparse.ArgumentParser(description="Genera cuadros encadenando corridas con --final")
    p.add_argument("entrada", help="archivo inicial de partículas (N x 7)")
    p.add_argument("--programa", help='comando de la versión a usar (defecto: la de Python)')
    p.add_argument("--cuadros", type=int, default=60, help="cuadros a generar después del inicial")
    p.add_argument("--pasos", type=int, default=5, help="pasos de leapfrog entre cuadros")
    p.add_argument("--dt", type=float, default=0.001, help="paso de tiempo")
    p.add_argument("--carpeta", default="data/generated/cuadros", help="carpeta de salida")
    a = p.parse_args(argv)

    os.makedirs(a.carpeta, exist_ok=True)
    # Barras normales para que las rutas sirvan también dentro de WSL
    ruta = lambda i: f"{a.carpeta}/cuadro_{i:03d}.txt".replace("\\", "/")

    shutil.copyfile(a.entrada, ruta(0))
    # Sin --programa se usa el mismo intérprete de Python que corre este script
    programa = shlex.split(a.programa) if a.programa else [sys.executable, "-m", "python_mp.bh"]
    for i in range(1, a.cuadros + 1):
        comando = programa + [ruta(i - 1), "--pasos", str(a.pasos), "--dt", str(a.dt), "--final", ruta(i)]
        subprocess.run(comando, check=True, stdout=subprocess.DEVNULL)
        print(f"cuadro {i}/{a.cuadros}  (t = {i * a.pasos * a.dt:g})", flush=True)
    print(f"listo: {a.cuadros + 1} cuadros en {a.carpeta}")


if __name__ == "__main__":
    main()

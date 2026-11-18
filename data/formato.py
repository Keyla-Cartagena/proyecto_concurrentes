"""Formato común de archivos de partículas.

Todas las versiones (Python, C, MPI, CUDA) leen y escriben el mismo formato:
un archivo de texto con N filas y 7 columnas separadas por espacios:

    x  y  z  vx  vy  vz  m

Se escribe con 17 cifras significativas para que un número double
se pueda leer de vuelta exactamente igual (sin perder precisión).
"""

import numpy as np

COLUMNAS = ("x", "y", "z", "vx", "vy", "vz", "m")


def escribir_particulas(ruta, pos, vel, masa):
    """Guarda las partículas en `ruta`.

    pos  : arreglo (N, 3) de posiciones
    vel  : arreglo (N, 3) de velocidades
    masa : arreglo (N,) de masas
    """
    pos = np.asarray(pos, dtype=np.float64)
    vel = np.asarray(vel, dtype=np.float64)
    masa = np.asarray(masa, dtype=np.float64)
    n = masa.shape[0]
    if pos.shape != (n, 3) or vel.shape != (n, 3):
        raise ValueError("pos y vel deben tener forma (N, 3) y masa forma (N,)")

    datos = np.column_stack([pos, vel, masa])
    np.savetxt(ruta, datos, fmt="%.17g")


def leer_particulas(ruta):
    """Lee un archivo de partículas y devuelve (pos, vel, masa)."""
    datos = np.loadtxt(ruta, dtype=np.float64, ndmin=2)
    if datos.shape[1] != 7:
        raise ValueError(f"se esperaban 7 columnas y el archivo tiene {datos.shape[1]}")

    pos = datos[:, 0:3].copy()
    vel = datos[:, 3:6].copy()
    masa = datos[:, 6].copy()
    validar_particulas(pos, vel, masa)
    return pos, vel, masa


def escribir_aceleraciones(ruta, acc):
    """Guarda las aceleraciones: N filas y 3 columnas (ax ay az), en el mismo
    orden que las partículas del archivo de entrada. Todas las versiones
    escriben este formato para poder compararlas con un solo script."""
    acc = np.asarray(acc, dtype=np.float64)
    if acc.ndim != 2 or acc.shape[1] != 3:
        raise ValueError("acc debe tener forma (N, 3)")
    np.savetxt(ruta, acc, fmt="%.17g")


def leer_aceleraciones(ruta):
    """Lee un archivo de aceleraciones (N, 3)."""
    acc = np.loadtxt(ruta, dtype=np.float64, ndmin=2)
    if acc.shape[1] != 3:
        raise ValueError(f"se esperaban 3 columnas y el archivo tiene {acc.shape[1]}")
    return acc


def validar_particulas(pos, vel, masa):
    """Comprueba que los datos tengan sentido físico. Lanza ValueError si no."""
    if not np.all(np.isfinite(pos)) or not np.all(np.isfinite(vel)):
        raise ValueError("hay posiciones o velocidades que no son finitas (NaN o inf)")
    if not np.all(masa > 0):
        raise ValueError("todas las masas deben ser positivas")

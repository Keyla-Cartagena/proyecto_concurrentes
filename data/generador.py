"""Generador de distribuciones de partículas.

Uso (desde la carpeta raíz del proyecto):

    python -m data.generador --dist uniforme --n 20000
    python -m data.generador --dist dos_cumulos --n 100000 --semilla 7
    python -m data.generador --dist concentrado --n 50000 --salida mi_archivo.txt

Distribuciones:
    uniforme     posiciones al azar en el cubo [0,1]^3, velocidad cero.
                 Es la distribución de desarrollo que pide el enunciado.
    dos_cumulos  dos cúmulos densos que se acercan entre sí (choque).
    concentrado  casi todas las partículas en un cubo diminuto.
    plummer      esfera densa en el centro con una cola dispersa.

Las tres últimas castigan un reparto ingenuo del trabajo, como la
distribución desconocida que se entrega el día de la demo.

En todas: masa de cada partícula = 1/N (masa total 1) y semilla fija,
para que dos corridas con la misma semilla den exactamente el mismo archivo.
"""

import argparse
import os

import numpy as np

from data.formato import escribir_particulas

SEMILLA_POR_DEFECTO = 42


def uniforme(n, rng):
    """Posiciones uniformes en [0,1]^3 y velocidades cero."""
    pos = rng.random((n, 3))
    vel = np.zeros((n, 3))
    return pos, vel


def _puntos_plummer(n, rng, radio_escala):
    """Posiciones de una esfera de Plummer centrada en el origen.

    En una esfera de Plummer, la fracción de masa dentro del radio r es
        M(r) = r^3 / (r^2 + a^2)^(3/2)
    Despejando r para una fracción u al azar en (0, 1):
        r = a / sqrt(u^(-2/3) - 1)
    Se limita u a 0.99 para no generar partículas absurdamente lejanas
    (la cola de Plummer es infinita).
    """
    u = rng.uniform(1e-6, 0.99, n)
    r = radio_escala / np.sqrt(u ** (-2.0 / 3.0) - 1.0)

    # Dirección al azar uniforme sobre la esfera
    cos_theta = rng.uniform(-1.0, 1.0, n)
    sin_theta = np.sqrt(1.0 - cos_theta ** 2)
    phi = rng.uniform(0.0, 2.0 * np.pi, n)
    direccion = np.column_stack([sin_theta * np.cos(phi), sin_theta * np.sin(phi), cos_theta])

    return r[:, None] * direccion


def plummer(n, rng, radio_escala=0.05):
    """Una esfera de Plummer centrada en (0.5, 0.5, 0.5), en reposo."""
    pos = _puntos_plummer(n, rng, radio_escala) + 0.5
    vel = np.zeros((n, 3))
    return pos, vel


def dos_cumulos(n, rng, radio_escala=0.03, velocidad=0.5):
    """Dos esferas de Plummer de N/2 partículas cada una que se acercan en x.

    Cúmulo A centrado en (0.3, 0.5, 0.5) con velocidad +velocidad en x.
    Cúmulo B centrado en (0.7, 0.5, 0.5) con velocidad -velocidad en x.
    """
    n_a = n // 2
    n_b = n - n_a

    pos_a = _puntos_plummer(n_a, rng, radio_escala) + np.array([0.3, 0.5, 0.5])
    pos_b = _puntos_plummer(n_b, rng, radio_escala) + np.array([0.7, 0.5, 0.5])

    vel_a = np.zeros((n_a, 3))
    vel_b = np.zeros((n_b, 3))
    vel_a[:, 0] = velocidad
    vel_b[:, 0] = -velocidad

    return np.vstack([pos_a, pos_b]), np.vstack([vel_a, vel_b])


def concentrado(n, rng, fraccion=0.95, lado=0.01):
    """Una fracción de las partículas en un cubo diminuto en el centro;
    el resto uniforme en [0,1]^3. Velocidades cero."""
    n_denso = int(round(fraccion * n))
    n_resto = n - n_denso

    esquina = 0.5 - lado / 2.0
    pos_denso = esquina + lado * rng.random((n_denso, 3))
    pos_resto = rng.random((n_resto, 3))

    pos = np.vstack([pos_denso, pos_resto])
    rng.shuffle(pos)  # mezclar para que el archivo no venga ordenado por región
    vel = np.zeros((n, 3))
    return pos, vel


DISTRIBUCIONES = {
    "uniforme": uniforme,
    "dos_cumulos": dos_cumulos,
    "concentrado": concentrado,
    "plummer": plummer,
}


def generar(dist, n, semilla=SEMILLA_POR_DEFECTO):
    """Devuelve (pos, vel, masa) para la distribución pedida."""
    if dist not in DISTRIBUCIONES:
        raise ValueError(f"distribución desconocida: {dist}. Opciones: {list(DISTRIBUCIONES)}")
    if n < 1:
        raise ValueError("n debe ser al menos 1")

    rng = np.random.default_rng(semilla)
    pos, vel = DISTRIBUCIONES[dist](n, rng)
    masa = np.full(n, 1.0 / n)
    return pos, vel, masa


def main():
    parser = argparse.ArgumentParser(description="Genera un archivo de partículas (N filas x 7 columnas).")
    parser.add_argument("--dist", choices=sorted(DISTRIBUCIONES), default="uniforme")
    parser.add_argument("--n", type=int, required=True, help="número de partículas")
    parser.add_argument("--semilla", type=int, default=SEMILLA_POR_DEFECTO)
    parser.add_argument("--salida", help="ruta del archivo (por defecto data/generated/<dist>_<n>.txt)")
    args = parser.parse_args()

    salida = args.salida or os.path.join("data", "generated", f"{args.dist}_{args.n}.txt")
    carpeta = os.path.dirname(salida)
    if carpeta:
        os.makedirs(carpeta, exist_ok=True)

    pos, vel, masa = generar(args.dist, args.n, args.semilla)
    escribir_particulas(salida, pos, vel, masa)
    print(f"{args.n} partículas '{args.dist}' (semilla {args.semilla}) -> {salida}")


if __name__ == "__main__":
    main()

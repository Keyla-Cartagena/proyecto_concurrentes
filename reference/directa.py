"""Suma directa O(N^2): la referencia exacta contra la que se verifica Barnes-Hut.

Aceleración de la partícula i (G = 1, suavizado eps):

    a_i = sum_{j != i}  m_j * (r_j - r_i) / (|r_j - r_i|^2 + eps^2)^(3/2)

Energía total:

    E = K + U
    K = sum_i 1/2 m_i |v_i|^2
    U = - sum_{i<j} m_i m_j / sqrt(|r_i - r_j|^2 + eps^2)

La potencial usa el MISMO eps que la fuerza; si no, la energía no se conserva
aunque el código esté bien.

Se calcula por bloques de filas para no crear una matriz N x N completa:
con N = 200 000 esa matriz ocuparía cientos de GB. Cada bloque compara
`tam_bloque` partículas contra todas las demás.

Uso:
    python -m reference.directa data/generated/uniforme_2000.txt --eps 0.01 --salida acc_directa.txt
"""

import argparse
import time

import numpy as np

EPS_POR_DEFECTO = 0.01

# Número máximo de pares que se procesan a la vez (controla la memoria:
# 4 millones de pares x 3 componentes x 8 bytes ~ 100 MB).
PARES_POR_BLOQUE = 4_000_000


def _tam_bloque(n):
    return max(1, PARES_POR_BLOQUE // max(n, 1))


def aceleraciones_directas(pos, masa, eps=EPS_POR_DEFECTO):
    """Devuelve las aceleraciones (N, 3) sumando todas las parejas."""
    pos = np.asarray(pos, dtype=np.float64)
    masa = np.asarray(masa, dtype=np.float64)
    n = pos.shape[0]
    acc = np.zeros((n, 3))
    paso = _tam_bloque(n)

    for inicio in range(0, n, paso):
        fin = min(inicio + paso, n)

        # d[k, j] = r_j - r_i   para i = inicio + k   -> forma (bloque, N, 3)
        d = pos[None, :, :] - pos[inicio:fin, None, :]
        dist2 = np.einsum("kjc,kjc->kj", d, d) + eps * eps

        # Con eps = 0 la diagonal da 0^-1.5 = inf; se anula justo después
        with np.errstate(divide="ignore"):
            inv_dist3 = dist2 ** -1.5
        # Excluir la interacción de cada partícula consigo misma
        filas = np.arange(fin - inicio)
        inv_dist3[filas, inicio + filas] = 0.0

        # a_i = sum_j m_j * d_ij / dist^3
        acc[inicio:fin] = np.einsum("kj,kjc->kc", inv_dist3 * masa[None, :], d)

    return acc


def energia_cinetica(vel, masa):
    vel = np.asarray(vel, dtype=np.float64)
    return 0.5 * np.sum(masa * np.einsum("ic,ic->i", vel, vel))


def energia_potencial(pos, masa, eps=EPS_POR_DEFECTO):
    """U = - sum_{i<j} m_i m_j / sqrt(|r_i - r_j|^2 + eps^2).

    Cuesta O(N^2): para N grande se calcula solo al inicio y al final,
    o cada cierto número de pasos, y fuera del tiempo que se mide."""
    pos = np.asarray(pos, dtype=np.float64)
    masa = np.asarray(masa, dtype=np.float64)
    n = pos.shape[0]
    paso = _tam_bloque(n)
    total = 0.0

    for inicio in range(0, n, paso):
        fin = min(inicio + paso, n)
        d = pos[None, :, :] - pos[inicio:fin, None, :]
        with np.errstate(divide="ignore"):
            inv_dist = (np.einsum("kjc,kjc->kj", d, d) + eps * eps) ** -0.5
        filas = np.arange(fin - inicio)
        inv_dist[filas, inicio + filas] = 0.0
        total += np.sum(masa[inicio:fin, None] * masa[None, :] * inv_dist)

    # Cada pareja (i, j) se sumó dos veces: como (i, j) y como (j, i)
    return -0.5 * total


def energia_total(pos, vel, masa, eps=EPS_POR_DEFECTO):
    return energia_cinetica(vel, masa) + energia_potencial(pos, masa, eps)


def main():
    from data.formato import escribir_aceleraciones, leer_particulas

    parser = argparse.ArgumentParser(description="Aceleraciones por suma directa O(N^2).")
    parser.add_argument("entrada", help="archivo de partículas (N x 7)")
    parser.add_argument("--eps", type=float, default=EPS_POR_DEFECTO)
    parser.add_argument("--salida", help="archivo donde guardar las aceleraciones (N x 3)")
    args = parser.parse_args()

    pos, vel, masa = leer_particulas(args.entrada)
    t0 = time.perf_counter()
    acc = aceleraciones_directas(pos, masa, args.eps)
    t1 = time.perf_counter()
    print(f"N = {len(masa)}, eps = {args.eps}: aceleraciones en {t1 - t0:.3f} s")
    print(f"energía total E = {energia_total(pos, vel, masa, args.eps):.10g}")

    if args.salida:
        escribir_aceleraciones(args.salida, acc)
        print(f"aceleraciones -> {args.salida}")


if __name__ == "__main__":
    main()

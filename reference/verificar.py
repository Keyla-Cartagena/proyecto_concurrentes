"""Verificación de correctitud: compara aceleraciones contra una referencia.

Para cada partícula i se calcula el error relativo

    err_i = |a_i - a_i_ref| / |a_i_ref|

y se resume con la mediana, el percentil 99 y el máximo. La referencia es la
suma directa O(N^2) (exacta salvo redondeo) o, si se indica, otro archivo de
aceleraciones (por ejemplo, la versión secuencial de Barnes-Hut para comprobar
que la versión paralela da lo mismo).

Uso (desde la raíz del proyecto):

    # Contra la suma directa (se calcula en el momento; útil con N <= 20 000)
    python -m reference.verificar data/generated/uniforme_5000.txt acc_bh.txt

    # Contra un archivo de referencia ya calculado
    python -m reference.verificar particulas.txt acc_openmp.txt --referencia acc_secuencial.txt

    # Con tolerancia: termina con código 1 si el p99 la supera
    python -m reference.verificar particulas.txt acc_bh.txt --tol-p99 0.01

    # Guardar el resumen en un CSV (una fila por corrida)
    python -m reference.verificar particulas.txt acc_bh.txt --csv benchmarks/verificacion.csv --etiqueta "secuencial theta=0.5"
"""

import argparse
import csv
import os
import sys

import numpy as np

from data.formato import leer_aceleraciones, leer_particulas
from reference.directa import EPS_POR_DEFECTO, aceleraciones_directas

# Por encima de este N la suma directa tarda más de ~15 s en este equipo
N_DIRECTA_RAPIDA = 20_000


def errores_relativos(acc, acc_ref):
    """Error relativo por partícula: |a - a_ref| / |a_ref|.

    Si una aceleración de referencia es exactamente cero (por ejemplo, una
    sola partícula), se usa el error absoluto para esa partícula."""
    acc = np.asarray(acc, dtype=np.float64)
    acc_ref = np.asarray(acc_ref, dtype=np.float64)
    if acc.shape != acc_ref.shape:
        raise ValueError(f"formas distintas: {acc.shape} y {acc_ref.shape}")

    diferencia = np.linalg.norm(acc - acc_ref, axis=1)
    magnitud = np.linalg.norm(acc_ref, axis=1)
    return np.where(magnitud > 0.0, diferencia / np.where(magnitud > 0.0, magnitud, 1.0), diferencia)


def resumir(errores):
    """Mediana, percentil 99, máximo y media de los errores relativos."""
    return {
        "n": int(errores.size),
        "mediana": float(np.median(errores)),
        "p99": float(np.percentile(errores, 99)),
        "maximo": float(np.max(errores)),
        "media": float(np.mean(errores)),
        "peor_particula": int(np.argmax(errores)),
    }


def imprimir_resumen(r):
    print(f"N = {r['n']}")
    print(f"  error relativo mediano : {r['mediana']:.3e}")
    print(f"  percentil 99           : {r['p99']:.3e}")
    print(f"  máximo                 : {r['maximo']:.3e}  (partícula {r['peor_particula']})")
    print(f"  media                  : {r['media']:.3e}")


def guardar_csv(ruta, etiqueta, r):
    nuevo = not os.path.exists(ruta)
    carpeta = os.path.dirname(ruta)
    if carpeta:
        os.makedirs(carpeta, exist_ok=True)
    with open(ruta, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(["etiqueta", "n", "mediana", "p99", "maximo", "media"])
        w.writerow([etiqueta, r["n"], r["mediana"], r["p99"], r["maximo"], r["media"]])


def main():
    parser = argparse.ArgumentParser(description="Compara aceleraciones contra la suma directa u otra referencia.")
    parser.add_argument("particulas", help="archivo de partículas (N x 7) usado en la corrida")
    parser.add_argument("aceleraciones", help="archivo de aceleraciones a verificar (N x 3)")
    parser.add_argument("--referencia", help="aceleraciones de referencia (N x 3); si falta, se usa la suma directa")
    parser.add_argument("--eps", type=float, default=EPS_POR_DEFECTO, help="suavizado (debe ser el mismo de la corrida)")
    parser.add_argument("--tol-p99", type=float, help="falla (código 1) si el percentil 99 supera este valor")
    parser.add_argument("--csv", help="agrega el resumen como una fila a este CSV")
    parser.add_argument("--etiqueta", default="", help="nombre de la corrida para el CSV")
    args = parser.parse_args()

    pos, _, masa = leer_particulas(args.particulas)
    acc = leer_aceleraciones(args.aceleraciones)
    if acc.shape[0] != masa.shape[0]:
        sys.exit(f"error: {acc.shape[0]} aceleraciones para {masa.shape[0]} partículas")

    if args.referencia:
        acc_ref = leer_aceleraciones(args.referencia)
        print(f"referencia: {args.referencia}")
    else:
        if masa.shape[0] > N_DIRECTA_RAPIDA:
            print(f"aviso: N = {masa.shape[0]}; la suma directa puede tardar varios minutos")
        acc_ref = aceleraciones_directas(pos, masa, args.eps)
        print(f"referencia: suma directa O(N^2), eps = {args.eps}")

    r = resumir(errores_relativos(acc, acc_ref))
    imprimir_resumen(r)

    if args.csv:
        guardar_csv(args.csv, args.etiqueta, r)
        print(f"resumen agregado a {args.csv}")

    if args.tol_p99 is not None:
        if r["p99"] > args.tol_p99:
            print(f"FALLA: p99 = {r['p99']:.3e} supera la tolerancia {args.tol_p99:.3e}")
            sys.exit(1)
        print(f"OK: p99 dentro de la tolerancia {args.tol_p99:.3e}")


if __name__ == "__main__":
    main()

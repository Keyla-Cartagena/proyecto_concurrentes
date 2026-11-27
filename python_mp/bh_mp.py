"""
Barnes-Hut en Python con multiprocessing: el mismo programa que bh.py, con
las fuerzas repartidas entre procesos (ver paralelo.py).

Uso (desde la raíz del proyecto):
    python -m python_mp.bh_mp data/generated/plummer_200000.txt --procesos 8
    python -m python_mp.bh_mp archivo.txt --procesos 4 --estrategia pipe --reparto estatico
"""

from python_mp import bh
from python_mp.paralelo import BLOQUE_GRUPOS, ESTRATEGIAS, REPARTOS, ProcesosBH


def main(argv=None):
    p = bh.crear_parser("Barnes-Hut en Python + NumPy con multiprocessing")
    p.add_argument("--procesos", type=int, default=4, help="procesos trabajadores (defecto 4)")
    p.add_argument("--estrategia", choices=ESTRATEGIAS, default="compartida",
                   help="cómo recibe el árbol cada proceso (defecto compartida)")
    p.add_argument("--reparto", choices=REPARTOS, default="dinamico", help="reparto de grupos (defecto dinamico)")
    p.add_argument("--bloque", type=int, default=BLOQUE_GRUPOS,
                   help=f"grupos por bloque en el reparto dinámico (defecto {BLOQUE_GRUPOS})")
    a = bh.leer_argumentos(argv, p)
    if a.procesos < 1 or a.bloque < 1:
        p.error("--procesos y --bloque deben ser al menos 1")

    with ProcesosBH(a.procesos, a.estrategia, a.reparto, a.bloque, a.tam_grupo, a.lote) as procesos:
        bh.simular(a, procesos, f"  procesos {a.procesos}  estrategia {a.estrategia}  "
                                f"reparto {a.reparto}  bloque {a.bloque}")


if __name__ == "__main__":
    main()

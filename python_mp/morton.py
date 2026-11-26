"""
Curva de Morton en NumPy, idéntica a c_common/morton.c.

Las mismas operaciones, en el mismo orden y con los mismos tipos que la
versión en C, para que las claves (y con ellas el árbol) salgan iguales:

1. Caja global: el CUBO más pequeño que contiene todas las partículas.
2. Cada coordenada se convierte en un entero de 21 bits (0 .. 2^21 - 1).
3. Se entrelazan los bits de x, y, z en una clave de 63 bits:
       clave = x20 y20 z20  x19 y19 z19  ...  x0 y0 z0
   Así, al ordenar por clave, cada celda del octree es un tramo contiguo.

Todo es vectorizado: cada función trabaja sobre las N partículas a la vez.
"""

import numpy as np

MORTON_BITS = 21
MORTON_NIVELES = MORTON_BITS
MORTON_MAX = (1 << MORTON_BITS) - 1


def calcular_caja(pos):
    """Cubo que contiene todas las partículas: (origen[3], lado)."""
    minimo = pos.min(axis=0)
    maximo = pos.max(axis=0)
    lado = float((maximo - minimo).max())
    if lado == 0.0:  # todas las partículas en el mismo punto
        lado = 1.0
    return minimo.astype(np.float64), lado


def expandir_bits(v):
    """Separa los 21 bits de cada entero dejando dos ceros entre bits:
    ...b2 b1 b0  ->  ...b2 0 0 b1 0 0 b0 (los "números mágicos" de C)."""
    x = v.astype(np.uint64) & np.uint64(0x1FFFFF)
    x = (x | (x << np.uint64(32))) & np.uint64(0x1F00000000FFFF)
    x = (x | (x << np.uint64(16))) & np.uint64(0x1F0000FF0000FF)
    x = (x | (x << np.uint64(8))) & np.uint64(0x100F00F00F00F00F)
    x = (x | (x << np.uint64(4))) & np.uint64(0x10C30C30C30C30C3)
    x = (x | (x << np.uint64(2))) & np.uint64(0x1249249249249249)
    return x


def cuantizar(valor, origen, lado):
    """Coordenada -> entero de 21 bits, igual que cuantizar() en C."""
    t = (valor - origen) / lado  # 0 .. 1
    q = t * float(1 << MORTON_BITS)
    q = np.where(q < 0.0, 0.0, q)
    q = np.where(q >= float(MORTON_MAX), float(MORTON_MAX), q)  # el máximo cae en la última celda
    return q.astype(np.uint32)  # trunca hacia cero, como el cast de C


def calcular_claves(pos, origen, lado):
    """Clave Morton de 63 bits de cada partícula (arreglo uint64 de N)."""
    x = expandir_bits(cuantizar(pos[:, 0], origen[0], lado))
    y = expandir_bits(cuantizar(pos[:, 1], origen[1], lado))
    z = expandir_bits(cuantizar(pos[:, 2], origen[2], lado))
    return (x << np.uint64(2)) | (y << np.uint64(1)) | z


def octante_en_nivel(claves, nivel):
    """Octante (0..7) en un nivel del árbol: nivel 0 = hijos de la raíz."""
    return ((claves >> np.uint64(3 * (MORTON_NIVELES - 1 - nivel))) & np.uint64(7)).astype(np.int64)


def ordenar_por_clave(claves):
    """Índices que ordenan las claves de menor a mayor.

    Ordenamiento ESTABLE (entre claves iguales se conserva el orden original),
    igual que el radix sort de C: así el orden final es el mismo."""
    return np.argsort(claves, kind="stable")
